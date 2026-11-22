"""Lesson 6.5: deciding what goes into the context window, in what order, and what it costs.

    uv run python tracks/06-prompt-and-context-engineering/lessons/05-context-engineering/context_builder.py

Everything here is measured directly: no model is involved. The question is
whether the context we build contains what the model needs, at what size,
and how much of each request a prompt cache can serve.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass

from aicourse.llm import estimate_tokens

PRODUCTS = ["Atlas router", "Nova phone", "Orbit watch", "Pulse earbuds", "Quill tablet", "Ridge speaker",
            "Sable laptop", "Terra camera", "Umbra monitor", "Vela keyboard"]
FILLER = ["Our support team is available every day of the week.",
          "Please keep your proof of purchase in a safe place.",
          "Many customers find the quick-start guide helpful.",
          "Firmware updates are released regularly to improve performance.",
          "You can find more answers in the community forum.",
          "Thank you for choosing our products."]


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    text: str
    answer: str
    doc_id: str


def make_corpus(seed: int = 0) -> tuple[list[Doc], list[Question]]:
    """Five help articles per product, each holding one fact, plus filler; one question per fact."""
    rng = random.Random(seed)
    docs, questions = [], []
    for product in PRODUCTS:
        facts = [
            ("warranty", f"The {product} comes with a {rng.choice([12, 18, 24, 36])}-month warranty.",
             f"How long is the warranty on the {product}?"),
            ("battery", f"A full charge of the {product} lasts about {rng.randrange(6, 40)} hours.",
             f"How long does the {product} battery last?"),
            ("reset", f"To reset the {product}, hold the power button for {rng.randrange(5, 20)} seconds.",
             f"How do I reset my {product}?"),
            ("returns", f"The {product} can be returned within {rng.choice([14, 30, 60])} days of delivery.",
             f"How many days do I have to return the {product}?"),
            ("price", f"The {product} costs {rng.randrange(49, 999)} dollars without a subscription.",
             f"How much does the {product} cost?"),
        ]
        for topic, fact, question in facts:
            doc_id = f"{product.split()[0].lower()}-{topic}"
            sentences = rng.sample(FILLER, 3) + [fact] + rng.sample(FILLER, 2)
            rng.shuffle(sentences)
            docs.append(Doc(doc_id, f"{product}: {topic}", " ".join(sentences)))
            answer = re.search(r"\d+", fact).group(0)
            questions.append(Question(question, answer, doc_id))
    return docs, questions


# --- Selection --------------------------------------------------------------------------------------------------------

WORD = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to for on my is how do i does long many much have what can in it".split())


def terms(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


class Ranker:
    """A compact BM25 (Track 7 builds it properly): scores documents by the query words they contain,
    weighting rare words more and long documents less."""

    def __init__(self, docs: list[Doc], k1: float = 1.2, b: float = 0.75) -> None:
        self.docs, self.k1, self.b = docs, k1, b
        self.tfs = [Counter(terms(d.title + " " + d.text)) for d in docs]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.average = sum(self.lengths) / len(docs)
        df = Counter(t for tf in self.tfs for t in tf)
        self.idf = {t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def rank(self, query: str) -> list[Doc]:
        q = terms(query)
        scores = []
        for doc, tf, length in zip(self.docs, self.tfs, self.lengths):
            s = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) /
                    (tf[t] + self.k1 * (1 - self.b + self.b * length / self.average)) for t in q)
            scores.append(s)
        return [d for _, d in sorted(zip(scores, self.docs), key=lambda pair: -pair[0])]


def pack(docs: list[Doc], budget_tokens: int) -> list[Doc]:
    """Take documents in order until the next one would not fit. Never cut a document in half."""
    chosen, used = [], 0
    for d in docs:
        size = estimate_tokens(render_context([d]))           # count what is actually sent, tags included
        if used + size > budget_tokens:
            break
        chosen.append(d)
        used += size
    return chosen


# --- Compression and ordering -------------------------------------------------------------------------------------------

def compress(doc: Doc, query: str) -> Doc:
    """Keep only the sentences that share a word with the query or contain a number. Extractive: the
    surviving text is the document's own words, so nothing is paraphrased into error."""
    wanted = set(terms(query))
    kept = [s for s in re.split(r"(?<=\.)\s+", doc.text) if wanted & set(terms(s)) or re.search(r"\d", s)]
    return Doc(doc.id, doc.title, " ".join(kept) or doc.text)


def edges_first(docs: list[Doc]) -> list[Doc]:
    """Order ranked documents so the best sit at the start and the end and the weakest in the middle,
    where models attend least reliably: 1, 3, 5, ..., 6, 4, 2."""
    return docs[0::2] + docs[1::2][::-1]


def render_context(docs: list[Doc]) -> str:
    return "\n\n".join(f'<document id="{d.id}" title="{d.title}">\n{d.text}\n</document>' for d in docs)


# --- Measuring a context strategy -----------------------------------------------------------------------------------------

@dataclass
class ContextScore:
    strategy: str
    contains_answer: float      # share of questions whose answer document made it into the context
    mean_tokens: float
    answer_share: float         # of the context, how much is the sentence that answers the question


def evaluate(strategy: str, docs: list[Doc], questions: list[Question], budget: int) -> ContextScore:
    ranker = Ranker(docs)
    hits = tokens = share = 0.0
    for q in questions:
        if strategy == "everything":
            chosen = docs
        elif strategy == "first that fit":
            chosen = pack(docs, budget)
        elif strategy == "ranked, packed":
            chosen = pack(ranker.rank(q.text), budget)
        elif strategy == "ranked, top 3":
            chosen = ranker.rank(q.text)[:3]
        elif strategy == "ranked, top 3, compressed":
            chosen = [compress(d, q.text) for d in ranker.rank(q.text)[:3]]
        else:
            raise ValueError(strategy)
        text = render_context(chosen)
        size = estimate_tokens(text)
        hit = any(d.id == q.doc_id for d in chosen)
        hits += hit
        tokens += size
        fact = next((s for d in chosen if d.id == q.doc_id for s in d.text.split(". ") if q.answer in s), "")
        share += estimate_tokens(fact) / size if hit else 0
    n = len(questions)
    return ContextScore(strategy, hits / n, tokens / n, share / n)


# --- Prompt caching ------------------------------------------------------------------------------------------------------

@dataclass
class CacheReport:
    input_tokens: int
    cached_tokens: int
    cost: float                 # relative to sending every token at the full input price

    @property
    def hit_rate(self) -> float:
        return self.cached_tokens / self.input_tokens


def simulate_cache(requests: list[list[str]], write_price: float = 1.25, read_price: float = 0.1,
                   minimum_prefix: int = 1024) -> CacheReport:
    """Each request is a list of blocks in the order they are sent (tools, system, documents, messages).
    A block is served from cache if it and every block before it match a previous request exactly:
    caching is a prefix match. New prefixes are written to the cache at a premium; matches are read cheaply.
    Prefixes shorter than `minimum_prefix` tokens are not cached at all."""
    seen: set[tuple[str, ...]] = set()
    total = cached = 0
    cost = 0.0
    for blocks in requests:
        sizes = [estimate_tokens(b) for b in blocks]
        total += sum(sizes)
        prefix_tokens, matched = 0, 0
        for i in range(len(blocks)):
            if tuple(blocks[:i + 1]) in seen:
                matched, prefix_tokens = i + 1, sum(sizes[:i + 1])
        if prefix_tokens < minimum_prefix:
            matched, prefix_tokens = 0, 0
        cached += prefix_tokens
        rest = sum(sizes) - prefix_tokens
        cost += prefix_tokens * read_price + rest * (write_price if sum(sizes) >= minimum_prefix else 1.0)
        for i in range(len(blocks)):
            seen.add(tuple(blocks[:i + 1]))
    return CacheReport(total, cached, cost / total)


def conversation_requests(system: str, documents: str, questions: list[str], stamp: str = "end"):
    """The requests a chat sends as it grows. A timestamp changes on every request; `stamp` says where
    it goes: "top" (before everything), "middle" (after the documents, before the history) or "end"
    (inside the newest user message)."""
    requests, history = [], []
    for i, question in enumerate(questions):
        now = f"Current time: 2026-11-22 10:{i:02d}:00"
        if stamp == "top":
            blocks = [now, system, documents] + history + [question]
        elif stamp == "middle":
            blocks = [system, documents, now] + history + [question]
        else:
            blocks = [system, documents] + history + [f"{now}\n{question}"]
        requests.append(blocks)
        history = history + [question]
        history = history + [f"answer {i}: " + "word " * 60]
    return requests


if __name__ == "__main__":
    docs, questions = make_corpus()
    print(f"{len(docs)} help articles, {len(questions)} questions, "
          f"{estimate_tokens(render_context(docs)):,} tokens if all are sent\n")
    print(f"{'strategy':28} {'answer in context':>18} {'tokens':>8} {'answer share':>13}")
    for strategy in ("everything", "first that fit", "ranked, packed", "ranked, top 3", "ranked, top 3, compressed"):
        s = evaluate(strategy, docs, questions, budget=1500)
        print(f"{strategy:28} {s.contains_answer:>18.0%} {s.mean_tokens:>8,.0f} {s.answer_share:>13.1%}")

    ranked = Ranker(docs).rank(questions[0].text)[:6]
    print(f"\nedges-first order of six ranked documents: {[ranked.index(d) + 1 for d in edges_first(ranked)]}")

    system = "You are the help-centre assistant. Answer only from the documents. " * 20
    documents = render_context(docs[:20])
    asks = [q.text for q in questions[:10]]
    print("\nprompt cache over a 10-turn conversation:")
    for label, where in (("timestamp at the very top", "top"),
                         ("timestamp after the documents", "middle"),
                         ("timestamp in the newest message", "end")):
        r = simulate_cache(conversation_requests(system, documents, asks, where))
        print(f"  {label:42} {r.hit_rate:>5.0%} of input tokens cached, cost {r.cost:.2f} of uncached")
