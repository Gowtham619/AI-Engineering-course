"""Lesson 6.7: improving a prompt by search, measured on held-out data.

    uv run python tracks/06-prompt-and-context-engineering/lessons/07-prompt-optimization/optimizer.py

A prompt is described by a configuration: which parts it includes and which
examples it shows. Optimizers search the configurations, scoring each on a
development set; the winner is then measured once on a test set it never saw.
The model is the course simulator (src/aicourse/simllm.py) unless AICOURSE_LLM is set.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace

from aicourse.llm import LLM
from aicourse.simllm import lesson_llm
from aicourse.tickets import CATEGORIES, DEFINITIONS, Ticket, generate_tickets

TASK = "Classify the support ticket inside <ticket> tags into one of: " + ", ".join(CATEGORIES) + "."
PARTS = {
    "definitions": "Definitions:\n" + "\n".join(f"- {k}: {v}" for k, v in DEFINITIONS.items()),
    "urgency_rule": "Urgency: high if the customer asks for it to be fixed today, immediately, urgently or asap; "
                    "otherwise low.",
    "null_rule": 'If the ticket has no order number, set "order_id" to null. Never invent one.',
    "role": "You are an experienced support lead.",
}
OUTPUT = 'Reply in JSON with the keys "category", "urgency" and "order_id".'
ONLY_JSON = " Respond with only the JSON object, no other text."


@dataclass(frozen=True)
class Config:
    parts: frozenset[str] = frozenset()
    only_json: bool = False
    examples: tuple[str, ...] = ()            # ticket IDs from the training set

    def describe(self) -> str:
        bits = sorted(self.parts) + (["only_json"] if self.only_json else []) + [f"{len(self.examples)} examples"]
        return ", ".join(bits)


def render(config: Config, pool: dict[str, Ticket]) -> str:
    sections = [PARTS["role"]] if "role" in config.parts else []
    sections.append(TASK)
    sections += [PARTS[p] for p in ("definitions", "urgency_rule", "null_rule") if p in config.parts]
    if config.examples:
        sections.append("Examples:\n" + "\n\n".join(
            f"Ticket: {pool[i].text}\nCategory: {pool[i].category}\nAnswer: "
            + json.dumps({"category": pool[i].category, "urgency": pool[i].urgency, "order_id": pool[i].order_id})
            for i in config.examples))
    sections.append(OUTPUT + (ONLY_JSON if config.only_json else ""))
    return "\n\n".join(sections)


# --- Scoring, with a budget ------------------------------------------------------------------------------------------

class Scorer:
    """Scores a configuration on a set of tickets: the share answered with every field right.
    Counts model calls, because every optimization step costs real requests."""

    def __init__(self, llm: LLM, pool: dict[str, Ticket]) -> None:
        self.llm, self.pool, self.calls = llm, pool, 0
        self._cache: dict[tuple, float] = {}

    def __call__(self, config: Config, tickets: list[Ticket]) -> float:
        key = (config, tuple(t.id for t in tickets))
        if key not in self._cache:
            system = render(config, self.pool)
            right = 0
            for t in tickets:
                self.calls += 1
                text = self.llm.complete([{"role": "user", "content": f"<ticket>{t.text}</ticket>"}], system=system).text
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    continue
                right += data == {"category": t.category, "urgency": t.urgency, "order_id": t.order_id}
            self._cache[key] = right / len(tickets)
        return self._cache[key]


# --- Optimizers ---------------------------------------------------------------------------------------------------------

def random_search(score: Scorer, dev: list[Ticket], train: list[Ticket], trials: int = 12, seed: int = 0) -> Config:
    """Sample configurations at random; keep the best. The baseline every smarter method must beat."""
    rng = random.Random(seed)
    best, best_score = Config(), -1.0
    for _ in range(trials):
        config = Config(frozenset(p for p in PARTS if rng.random() < 0.5), rng.random() < 0.5,
                        tuple(t.id for t in rng.sample(train, rng.choice([0, 2, 4]))))
        s = score(config, dev)
        if s > best_score:
            best, best_score = config, s
    return best


def greedy_search(score: Scorer, dev: list[Ticket], start: Config = Config()) -> Config:
    """Coordinate ascent: try flipping each switch; keep the single best improvement; repeat until nothing helps.
    One change at a time, so every kept change has a measured reason."""
    current, current_score = start, score(start, dev)
    while True:
        moves = [replace(current, parts=current.parts ^ {p}) for p in PARTS]
        moves.append(replace(current, only_json=not current.only_json))
        scored = [(score(m, dev), m) for m in moves]
        best_score, best = max(scored, key=lambda pair: pair[0])
        if best_score <= current_score:
            return current
        current, current_score = best, best_score


def select_examples(score: Scorer, dev: list[Ticket], train: list[Ticket], base: Config, k: int = 4,
                    candidates: int = 12, seed: int = 0) -> Config:
    """Add examples one at a time, each chosen among candidates from the training set as the one that raises
    the dev score most; stop at k or when none helps. (Optimizers such as DSPy's bootstrap a pool of
    candidate examples from the model's own correct outputs; here the training labels serve.)"""
    rng = random.Random(seed)
    current, current_score = base, score(base, dev)
    for _ in range(k):
        options = rng.sample([t for t in train if t.id not in current.examples], candidates)
        scored = [(score(replace(current, examples=current.examples + (t.id,)), dev), t) for t in options]
        best_score, best = max(scored, key=lambda pair: pair[0])
        if best_score <= current_score:
            break
        current, current_score = replace(current, examples=current.examples + (best.id,)), best_score
    return current


def split(n_train: int = 200, n_dev: int = 100, n_test: int = 300, seed: int = 21):
    tickets = generate_tickets(n_train + n_dev + n_test, seed=seed)
    return tickets[:n_train], tickets[n_train:n_train + n_dev], tickets[n_train + n_dev:]


if __name__ == "__main__":
    llm = lesson_llm()
    train, dev, test = split()
    pool = {t.id: t for t in train}
    print(f"{len(train)} training, {len(dev)} development, {len(test)} test tickets. Model: {llm.model}\n")
    print(f"{'method':34} {'dev':>6} {'test':>6} {'model calls':>12}   prompt")

    hand = Config(frozenset({"definitions", "urgency_rule", "null_rule"}), only_json=True)
    for label, run in (("starting prompt (task only)", lambda s: Config()),
                       ("written by hand, from lesson 6.2", lambda s: hand),
                       ("random search, 12 trials", lambda s: random_search(s, dev, train)),
                       ("greedy search", lambda s: greedy_search(s, dev)),
                       ("greedy, then example selection", lambda s: select_examples(s, dev, train, greedy_search(s, dev)))):
        scorer = Scorer(llm, pool)
        config = run(scorer)
        calls = scorer.calls
        print(f"{label:34} {scorer(config, dev):>6.1%} {scorer(config, test):>6.1%} {calls:>12,}   {config.describe()}")

    print("\nthe same greedy search with a smaller development set:")
    for size in (10, 25, 100):
        scorer = Scorer(llm, pool)
        config = select_examples(scorer, dev[:size], train, greedy_search(scorer, dev[:size]))
        print(f"  {size:>3} dev tickets: dev {scorer(config, dev[:size]):.1%}, test {scorer(config, test):.1%}   "
              f"{config.describe()}")
