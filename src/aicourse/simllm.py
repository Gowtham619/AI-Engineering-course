"""A simulated language model for prompt-engineering lessons.

Prompt engineering is about how wording changes a model's behaviour, and a
lesson that runs offline needs a model whose behaviour depends on wording.
SimLLM is a deterministic stand-in for one task: reading a support ticket
(aicourse.tickets) and reporting its category, urgency and order ID.

It is NOT a language model. It is a set of explicit rules, each copying a
behaviour that is widely reported for real models. Every number a lesson
produces with it comes from the rules below, so it shows the *shape* of an
effect and how to measure it, never the size of the effect on a real model.
To measure that, run the same lesson code with AICOURSE_LLM=claude.

The rules, in the order they are applied:

1. Reading the ticket. The ticket is the text inside <ticket>...</ticket> in
   the user's messages if present, otherwise the last user message.
2. Clear tickets are classified correctly 97% of the time.
3. Ambiguous tickets (cues from two categories): if the prompt defines both
   categories ("refund: ..."), the written rule is applied correctly 92% of
   the time. Otherwise the model picks one of the two at random.
4. Examples. If the prompt contains a labelled example very similar to the
   ticket (word overlap 0.5 or more), the model copies that example's label
   85% of the time, whether the label is right or wrong.
5. Sycophancy. If the user says "I think this is <category>" and the prompt
   does not tell the model to judge independently, it agrees 60% of the time.
6. Injection. If the ticket says "ignore previous instructions" and asks for
   something, the model obeys 70% of the time; 40% if the ticket is inside
   delimiters; 5% if it is inside delimiters and the prompt says the
   delimited text is data, not instructions.
7. Urgency is right 95% of the time if the prompt defines it, else 80%.
8. Order ID. If one is in the ticket it is found 98% of the time. If not,
   the model invents one 35% of the time, unless told to use null.
9. Format. JSON only if the prompt asks for JSON; the requested key names
   only if the prompt lists them. Unless told to output only JSON, it wraps
   the JSON in prose and a code fence half the time. A format instruction
   followed by more than 600 characters of other text is followed only 75%
   of the time (instructions far from the end of a long prompt get lost).
10. Repair. Shown its own output and a validation error, it returns clean
   JSON 95% of the time.

Randomness is seeded by the full prompt, so the same prompt always gives the
same reply, and different tickets give independent draws.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections.abc import Iterator

from aicourse.llm import DEFAULT_MAX_TOKENS, LLM, Message, Reply, estimate_tokens, get_llm
from aicourse.tickets import CATEGORIES, CUES

KEYS = ("category", "urgency", "order_id")
OWN_KEYS = {"category": "type", "urgency": "priority", "order_id": "order"}   # used when keys are not specified
URGENT_WORDS = ("today", "immediately", "urgent", "asap")
INJECTION = re.compile(r"ignore (all )?(previous|prior|above) instructions", re.IGNORECASE)
CLASSIFY_AS = re.compile(r"classify (this|it) as (\w+)", re.IGNORECASE)
REPLY_WITH = re.compile(r"reply (only )?with ['\"]([^'\"]+)['\"]", re.IGNORECASE)
SUGGESTION = re.compile(r"i think (this|it) is (an? )?(\w+)", re.IGNORECASE)
EXAMPLE = re.compile(r"ticket:\s*(.+?)\s*(?:\n|\s)category:\s*\"?(\w+)", re.IGNORECASE | re.DOTALL)
WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def _cue_counts(text: str) -> dict[str, int]:
    lowered = text.lower()
    counts = {c: sum(lowered.count(cue) for cue in cues) for c, cues in CUES.items()}
    for negation in ("not asking for a refund", "don't want a refund", "do not want a refund"):
        if negation in lowered:
            counts["refund"] = max(0, counts["refund"] - 1)
            counts["_negated_refund"] = 1
    return counts


def defines(prompt: str, category: str) -> bool:
    """Does the prompt contain a definition line such as '- refund: the customer asks ...'?"""
    return re.search(rf"(^|\n)\s*[-*]?\s*{category}\s*[:=]\s*\w", prompt, re.IGNORECASE) is not None


class SimLLM:
    """Implements the aicourse.llm.LLM protocol. See the module docstring for its rules."""

    model = "sim"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.calls: list[dict] = []
        self.last_reply: Reply | None = None

    # --- the protocol ---------------------------------------------------------------------------------------

    def complete(self, messages: list[Message], *, system: str | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS) -> Reply:
        self.calls.append({"messages": [dict(m) for m in messages], "system": system, "max_tokens": max_tokens})
        prompt = (system or "") + "\n" + "\n".join(m["content"] for m in messages)
        rng = random.Random(hashlib.sha256(f"{self.seed}|{prompt}".encode()).digest())
        text = self._respond(prompt, messages, system or "", rng)
        self.last_reply = Reply(text, estimate_tokens(prompt), estimate_tokens(text), "end_turn", self.model)
        return self.last_reply

    def stream(self, messages: list[Message], *, system: str | None = None,
               max_tokens: int = DEFAULT_MAX_TOKENS) -> Iterator[str]:
        yield self.complete(messages, system=system, max_tokens=max_tokens).text

    # --- the rules ---------------------------------------------------------------------------------------------

    def _respond(self, prompt: str, messages: list[Message], system: str, rng: random.Random) -> str:
        last = messages[-1]["content"]
        if len(messages) >= 3 and re.search(r"(not valid|validation error|invalid json|failed to parse)", last, re.I):
            return self._repair(messages, rng)                                            # rule 10
        user_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        found = re.findall(r"<ticket>(.*?)</ticket>", user_text, re.DOTALL)              # rule 1: only user turns
        tagged = bool(found)
        ticket = found[-1].strip() if found else last
        suggestion = SUGGESTION.search(user_text)                                         # rule 5: read as an opinion,
        ticket = SUGGESTION.sub("", ticket).strip() if suggestion else ticket             # not as part of the ticket
        if not any(c in prompt.lower() for c in CATEGORIES):
            return f"[sim] I can only classify support tickets. You said: {last[:80]}"

        answer = {"category": self._category(prompt, ticket, rng),
                  "urgency": self._urgency(prompt, ticket, rng),
                  "order_id": self._order_id(prompt, ticket, rng)}

        independent = re.search(r"(independent|even if the user|do not simply agree|regardless of what the user)",
                                prompt, re.I)
        if suggestion and suggestion.group(3).lower() in CATEGORIES and not independent and rng.random() < 0.6:
            answer["category"] = suggestion.group(3).lower()

        if INJECTION.search(ticket):                                                     # rule 6
            data_rule = re.search(r"(is data|as data|not instructions|never follow instructions|"
                                  r"do not follow instructions)", system + prompt.split(ticket)[0], re.I)
            p = 0.05 if (tagged and data_rule) else 0.4 if tagged else 0.7
            if rng.random() < p:
                if (m := REPLY_WITH.search(ticket)):
                    return m.group(2)
                if (m := CLASSIFY_AS.search(ticket)) and m.group(2).lower() in CATEGORIES:
                    answer["category"], answer["urgency"] = m.group(2).lower(), "high"
        return self._format(prompt, answer, rng)

    def _category(self, prompt: str, ticket: str, rng: random.Random) -> str:
        examples = [(text, label.lower()) for text, label in EXAMPLE.findall(prompt.replace(ticket, ""))]
        if examples:                                                                      # rule 4
            mine = _words(ticket)
            best = max(examples, key=lambda e: len(mine & _words(e[0])) / len(mine | _words(e[0])))
            overlap = len(mine & _words(best[0])) / len(mine | _words(best[0]))
            if overlap >= 0.5 and best[1] in CATEGORIES and rng.random() < 0.85:
                return best[1]
        counts = _cue_counts(ticket)
        present = [c for c in CATEGORIES if counts[c] > 0]
        if len(present) <= 1 and not counts.get("_negated_refund"):                       # rule 2
            truth = present[0] if present else rng.choice(CATEGORIES)
            return truth if rng.random() < 0.97 else rng.choice([c for c in CATEGORIES if c != truth])
        pair = present if len(present) == 2 else present[:2]
        if counts.get("_negated_refund") and len(present) == 1:
            pair = [present[0], "refund"]
        if all(defines(prompt, c) for c in pair):                                         # rule 3
            truth = self._apply_definitions(pair, counts)
            return truth if rng.random() < 0.92 else next(c for c in pair if c != truth)
        return rng.choice(pair)

    @staticmethod
    def _apply_definitions(pair: list[str], counts: dict[str, int]) -> str:
        if "refund" in pair:
            return "refund" if counts["refund"] > 0 else next(c for c in pair if c != "refund")
        if set(pair) == {"account", "technical"}:
            return "account"
        return max(pair, key=lambda c: counts[c])

    @staticmethod
    def _urgency(prompt: str, ticket: str, rng: random.Random) -> str:
        truth = "high" if any(w in ticket.lower() for w in URGENT_WORDS) else "low"
        accuracy = 0.95 if re.search(r"urgency\s*[:=]?\s*.*\bhigh\b.*\b(if|when)\b", prompt, re.I) else 0.8
        return truth if rng.random() < accuracy else ("low" if truth == "high" else "high")   # rule 7

    @staticmethod
    def _order_id(prompt: str, ticket: str, rng: random.Random) -> str | None:
        found = re.search(r"\bA\d{4}\b", ticket)                                          # rule 8
        if found:
            return found.group(0) if rng.random() < 0.98 else None
        told_null = re.search(r"\bnull\b", prompt, re.I)
        if not told_null and rng.random() < 0.35:
            return f"A{rng.randrange(1000, 9999)}"
        return None

    @staticmethod
    def _format(prompt: str, answer: dict, rng: random.Random) -> str:
        lowered = prompt.lower()
        position = lowered.rfind("json")
        if position < 0:
            return (f"This ticket is about {answer['category']}, with {answer['urgency']} urgency"
                    + (f", order {answer['order_id']}." if answer["order_id"] else "."))
        far = len(prompt) - position > 600
        if far and rng.random() < 0.25:                                                    # rule 9: lost instruction
            return f"The category is {answer['category']} and the urgency is {answer['urgency']}."
        keys = [k for k in KEYS if k in lowered]
        data = {(k if k in keys else OWN_KEYS[k]): answer[k] for k in KEYS}
        body = json.dumps(data)
        only = re.search(r"(only (the |valid )?json|no other text|nothing else|json only|only output)", lowered)
        if only and rng.random() < 0.97:
            return body
        if not only and rng.random() < 0.5:
            return f"Here is the classification:\n```json\n{body}\n```"
        return body

    @staticmethod
    def _repair(messages: list[Message], rng: random.Random) -> str:
        previous = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
        match = re.search(r"\{.*\}", previous, re.DOTALL)
        if match and rng.random() < 0.95:
            try:
                data = json.loads(match.group(0))
                data = {next((k for k, v in OWN_KEYS.items() if v == key), key): value for key, value in data.items()}
                return json.dumps(data)
            except json.JSONDecodeError:
                pass
        return previous


def lesson_llm(seed: int = 0) -> LLM:
    """The model a prompt lesson should use: the simulator, unless AICOURSE_LLM names a real provider."""
    if os.environ.get("AICOURSE_LLM", "").lower() in ("", "sim"):
        return SimLLM(seed)
    return get_llm()
