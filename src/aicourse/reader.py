"""A simulated RAG reader: answers questions about aicourse.docset from the numbered sources in its prompt.

RAG lessons need a model that reads retrieved passages and answers, offline and
free. SimReader implements the aicourse.llm.LLM protocol with explicit rules,
each copying behaviour reported for real models. Like aicourse.simllm, it is NOT
a language model: generation numbers produced with it show the shape of an
effect and how to measure it, never its size on a real model. Retrieval,
ingestion and chunking numbers in the lessons do not depend on it at all.

The prompt format (build with `rag_prompt`):

    Answer the question using only the numbered sources. <instructions>
    <sources>
    [1] (Nova phone user guide > Battery and charging) A full charge of the Nova phone lasts ...
    [2] ...
    </sources>
    Question: how long does the battery of the Nova phone last

The rules, applied in order:

1. Reading. The reader finds the attribute asked about (battery, warranty,
   reset, weight, ...) and the product named in the question, then looks in
   every source for a value of that attribute, attributed to a product by the
   sentence or by the source's title.
2. Lost in the middle. With 8 or more sources, a source in the middle third
   is overlooked 30% of the time.
3. The right product found: it answers with that value.
4. Only other products found (distractors): it answers with another
   product's value 50% of the time, unless the prompt tells it to use only
   information about the product asked about.
5. Nothing found: if the prompt tells it to say when it does not know, it
   refuses 95% of the time; otherwise it invents a plausible value 60% of the
   time. With no sources at all (closed book) the same rule applies.
6. Multi-hop ("the product that uses the same charger as X"): if the sources
   contain both X's compatibility section and the partner's fact, it chains
   them correctly 70% of the time; otherwise rules 3 to 5 apply, so it answers
   about X itself if X's own fact is present, or may pick up the partner's
   value as a distractor.
7. Comparisons ("which is heavier, A or B"): correct if both weights are in
   the sources; a guess otherwise.
8. Citations. If the prompt asks for citations, it cites the source it used,
   and cites a neighbouring number instead 8% of the time.

Randomness is seeded by the full prompt, so the same prompt gives the same reply.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass

from aicourse.docset import BRANDS, KINDS
from aicourse.llm import DEFAULT_MAX_TOKENS, Message, Reply, estimate_tokens

PRODUCT = re.compile(r"\b(" + "|".join(BRANDS) + r") (" + "|".join(KINDS) + r")\b", re.IGNORECASE)
REFUSE_INSTRUCTION = re.compile(r"(say (that )?you don.t know|if the (sources|context) do(es)? not contain|"
                                r"answer .i don.t know.|do not guess)", re.IGNORECASE)
SAME_PRODUCT_INSTRUCTION = re.compile(r"(only (use )?information about the product|the exact product asked)", re.IGNORECASE)
CITE_INSTRUCTION = re.compile(r"\bcite\b|\bcitation", re.IGNORECASE)
REFUSAL = "I don't know: the sources do not contain the answer."

# attribute -> (question keywords, value pattern in documents, answer format, plausible range for inventions)
ATTRIBUTES = {
    "charge_time": (("charge time", "charging time", "take to charge", "to charge"),
                    re.compile(r"takes (\d+) minutes"), "{v} minutes", (30, 180)),
    "battery": (("battery", "full charge", "charge last", "charge of the"),
                re.compile(r"lasts about (\d+) hours"), "{v} hours", (5, 60)),
    "warranty": (("warranty", "guarantee"), re.compile(r"(\d+)-month warranty"), "{v} months", (6, 48)),
    "reset": (("reset",), re.compile(r"hold the power button for (\d+) seconds"), "{v} seconds", (3, 30)),
    "weight": (("weigh", "heavier"), re.compile(r"Weight(?: of the [A-Z]\w+ \w+ is|\s*\|?)\s*(\d+) g", re.I), "{v} g", (20, 900)),
    "water": (("water", "waterproof"), re.compile(r"Water resistance(?: of the [A-Z]\w+ \w+ is|\s*\|?)\s*(IP\w+|none)", re.I), "{v}", None),
    "price": (("cost", "price"), re.compile(r"Price(?: of the [A-Z]\w+ \w+ is|\s*\|?)\s*\$(\d+)", re.I), "${v}", (49, 1200)),
}
PARTNER = re.compile(r"uses the same charger as the ([A-Z]\w+ \w+)")


def rag_prompt(question: str, passages: list[tuple[str, str]], instructions: str = "") -> str:
    """passages: (label, text) pairs, e.g. ("Nova phone user guide > Warranty", "The Nova phone comes ...")."""
    sources = "\n".join(f"[{i}] ({label}) {' '.join(text.split())}" for i, (label, text) in enumerate(passages, start=1))
    return (f"Answer the question using only the numbered sources. {instructions}\n"
            f"<sources>\n{sources}\n</sources>\nQuestion: {question}")


@dataclass
class Source:
    number: int
    label: str
    text: str

    def product(self) -> str | None:
        found = PRODUCT.search(self.label)
        return found.group(0).lower() if found else None


def parse_sources(prompt: str) -> list[Source]:
    block = re.search(r"<sources>\n?(.*?)</sources>", prompt, re.DOTALL)
    if not block:
        return []
    return [Source(int(n), label, text.strip())
            for n, label, text in re.findall(r"\[(\d+)\] \(([^)]*)\) (.*?)(?=\n\[\d+\] \(|\Z)", block.group(1), re.DOTALL)]


def attribute_of(question: str) -> str | None:
    lowered = question.lower()
    return next((a for a, (keys, *_) in ATTRIBUTES.items() if any(k in lowered for k in keys)), None)


def find_values(sources: list[Source], attribute: str) -> list[tuple[Source, str, str | None]]:
    """(source, value, product) for every value of the attribute in the sources."""
    pattern = ATTRIBUTES[attribute][1]
    out = []
    for s in sources:
        for sentence in re.split(r"(?<=\.)\s+", s.text):          # tables stay whole: "Weight | 173 g |"
            for match in pattern.finditer(sentence):
                named = PRODUCT.search(sentence)
                out.append((s, match.group(1), (named.group(0).lower() if named else s.product())))
    return out


class SimReader:
    model = "sim-reader"

    def __init__(self, seed: int = 0) -> None:
        self.seed, self.calls, self.last_reply = seed, [], None

    def complete(self, messages: list[Message], *, system: str | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS) -> Reply:
        self.calls.append({"messages": [dict(m) for m in messages], "system": system})
        prompt = (system or "") + "\n" + "\n".join(m["content"] for m in messages)
        rng = random.Random(hashlib.sha256(f"{self.seed}|{prompt}".encode()).digest())
        text = self._answer(prompt, rng)
        self.last_reply = Reply(text, estimate_tokens(prompt), estimate_tokens(text), "end_turn", self.model)
        return self.last_reply

    def stream(self, messages: list[Message], *, system: str | None = None,
               max_tokens: int = DEFAULT_MAX_TOKENS) -> Iterator[str]:
        yield self.complete(messages, system=system, max_tokens=max_tokens).text

    # --- the rules ---------------------------------------------------------------------------------------------------

    def _answer(self, prompt: str, rng: random.Random) -> str:
        question = prompt.rsplit("Question:", 1)[-1].strip()
        sources = parse_sources(prompt)
        if len(sources) >= 8:                                                       # rule 2
            third = len(sources) // 3
            sources = [s for i, s in enumerate(sources) if not (third <= i < len(sources) - third and rng.random() < 0.3)]
        cite = bool(CITE_INSTRUCTION.search(prompt))
        refuse = bool(REFUSE_INSTRUCTION.search(prompt))

        def cited(source: Source) -> str:                                            # rule 8
            if not cite:
                return ""
            n = source.number if rng.random() >= 0.08 else max(1, source.number + rng.choice([-1, 1]))
            return f" [{n}]"

        products = [m.group(0) for m in PRODUCT.finditer(question)]
        lowered = question.lower()
        if "heavier" in lowered and len(products) == 2:                              # rule 7
            weights = {p: [(s, v) for s, v, owner in find_values(sources, "weight") if owner == p.lower()] for p in products}
            if all(weights.values()):
                a, b = products
                winner = a if int(weights[a][0][1]) > int(weights[b][0][1]) else b
                return f"The {winner} is heavier.{cited(weights[winner][0][0])}"
            return self._unknown(None, products[0], refuse, rng, guess=rng.choice(products) + " is heavier.")

        attribute = attribute_of(question)
        if not products:
            return REFUSAL
        if attribute is None:                                       # a fact no document covers: rule 5
            return self._unknown(None, products[0], refuse, rng, guess=self._invented_fact(products[0], lowered, rng))
        product = products[0]
        if "same charger as" in lowered:                                             # rule 6
            hops = [(s, m.group(1)) for s in sources if s.product() == product.lower() for m in PARTNER.finditer(s.text)]
            if hops:
                partner = hops[0][1]
                partner_values = [(s, v) for s, v, owner in find_values(sources, attribute) if owner == partner.lower()]
                if partner_values and rng.random() < 0.7:
                    s, v = partner_values[0]
                    return f"The {partner} uses the same charger; its {attribute} is {self._fmt(attribute, v)}.{cited(s)}"
        values = find_values(sources, attribute)
        own = [(s, v) for s, v, owner in values if owner == product.lower()]
        if own:                                                                      # rule 3
            s, v = own[0]
            return f"The {attribute.replace('_', ' ')} of the {product} is {self._fmt(attribute, v)}.{cited(s)}"
        others = [(s, v) for s, v, owner in values if owner and owner != product.lower()]
        if others and not SAME_PRODUCT_INSTRUCTION.search(prompt) and rng.random() < 0.5:   # rule 4
            s, v = others[0]
            return f"The {attribute.replace('_', ' ')} of the {product} is {self._fmt(attribute, v)}.{cited(s)}"
        return self._unknown(attribute, product, refuse, rng)                        # rule 5

    @staticmethod
    def _invented_fact(product: str, question: str, rng: random.Random) -> str:
        if "colour" in question or "color" in question:
            return f"{product} is available in {rng.choice(['black and silver', 'graphite, blue and white', 'black only'])}."
        if "wireless" in question:
            return f"{product} {rng.choice(['supports', 'does not support'])} wireless charging."
        if "screen" in question:
            return f"{product} has a {rng.choice(['6.1', '10.9', '1.4'])}-inch screen."
        return f"{product} does that."

    @staticmethod
    def _fmt(attribute: str, value: str) -> str:
        return ATTRIBUTES[attribute][2].format(v=value)

    def _unknown(self, attribute: str | None, product: str, refuse: bool, rng: random.Random, guess: str = "") -> str:
        if refuse and rng.random() < 0.95:
            return REFUSAL
        if rng.random() < 0.6:
            if guess:
                return f"The {guess}"
            if attribute and ATTRIBUTES[attribute][3]:
                low, high = ATTRIBUTES[attribute][3]
                return f"The {attribute.replace('_', ' ')} of the {product} is {self._fmt(attribute, str(rng.randrange(low, high)))}."
            if attribute == "water":
                return f"The water rating of the {product} is {rng.choice(['IP67', 'IP68'])}."
        return REFUSAL


# --- Scoring answers -----------------------------------------------------------------------------------------------------

def normalize(text: str) -> str:
    return " ".join(text.lower().replace("$", "$ ").split())


def answer_correct(reply: str, gold: str | None) -> bool:
    """For an unanswerable question (gold None) only a refusal is correct. Otherwise the gold value must appear
    in the reply as a whole token sequence, and the reply must not be a refusal."""
    refused = reply.strip().startswith("I don't know")
    if gold is None:
        return refused
    if refused:
        return False
    return f" {normalize(gold)} " in f" {normalize(re.sub(r'[.,;\[\]]', ' ', reply))} "


def citations(reply: str) -> list[int]:
    return [int(n) for n in re.findall(r"\[(\d+)\]", reply)]
