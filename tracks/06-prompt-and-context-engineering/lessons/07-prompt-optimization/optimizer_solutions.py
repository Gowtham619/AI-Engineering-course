"""Solutions for lesson 6.7.

    uv run python tracks/06-prompt-and-context-engineering/lessons/07-prompt-optimization/optimizer_solutions.py
"""
from __future__ import annotations

from dataclasses import replace

import optimizer
from aicourse.simllm import lesson_llm
from aicourse.tickets import Ticket
from optimizer import PARTS, Config, Scorer, greedy_search, select_examples, split


# 1. Spend less: drop weak candidates early ---------------------------------------------------------------------------

def successive_halving(score: Scorer, candidates: list[Config], dev: list[Ticket], start: int = 10) -> Config:
    """Score every candidate on a few tickets, keep the better half, double the tickets, repeat.
    Most of the budget goes to the candidates that might win."""
    size = start
    while len(candidates) > 1 and size < len(dev):
        ranked = sorted(candidates, key=lambda c: -score(c, dev[:size]))
        candidates = ranked[:max(1, len(ranked) // 2)]
        size *= 2
    return max(candidates, key=lambda c: score(c, dev))


def all_part_combinations() -> list[Config]:
    names = sorted(PARTS)
    configs = []
    for mask in range(2 ** len(names)):
        parts = frozenset(n for i, n in enumerate(names) if mask >> i & 1)
        configs += [Config(parts, False), Config(parts, True)]
    return configs


# 2. Check the winner on data the search never touched ------------------------------------------------------------------

def honest_score(score: Scorer, chosen: Config, dev_a: list[Ticket], dev_b: list[Ticket]) -> tuple[float, float]:
    """The search used dev_a. Its score there is optimistic; dev_b, unseen, is the honest estimate."""
    return score(chosen, dev_a), score(chosen, dev_b)


# 3. Search the wording, not only the parts -------------------------------------------------------------------------------

OUTPUT_WORDINGS = [
    'Reply in JSON with the keys "category", "urgency" and "order_id".',
    "Return JSON.",
    'Respond with a JSON object containing "category", "urgency", "order_id".',
]


def wording_search(score: Scorer, base: Config, dev: list[Ticket]) -> list[tuple[str, float]]:
    results = []
    original = optimizer.OUTPUT
    try:
        for wording in OUTPUT_WORDINGS:
            optimizer.OUTPUT = wording
            score._cache.clear()
            results.append((wording, score(base, dev)))
    finally:
        optimizer.OUTPUT = original
        score._cache.clear()
    return results


if __name__ == "__main__":
    llm = lesson_llm()
    train, dev, test = split()
    pool = {t.id: t for t in train}

    exhaustive = Scorer(llm, pool)
    best_all = max(all_part_combinations(), key=lambda c: exhaustive(c, dev))
    halving = Scorer(llm, pool)
    best_half = successive_halving(halving, all_part_combinations(), dev)
    print(f"exhaustive over {len(all_part_combinations())} prompts: {exhaustive.calls:,} calls -> {best_all.describe()}")
    print(f"successive halving:              {halving.calls:,} calls -> {best_half.describe()}")

    scorer = Scorer(llm, pool)
    chosen = select_examples(scorer, dev[:50], train, greedy_search(scorer, dev[:50]))
    searched, unseen = honest_score(scorer, chosen, dev[:50], dev[50:])
    print(f"\nsearched on 50 dev tickets: {searched:.1%} there, {unseen:.1%} on the other 50, {scorer(chosen, test):.1%} on test")

    print("\noutput instruction wordings, with the best parts:")
    for wording, s in wording_search(Scorer(llm, pool), replace(best_all, only_json=False), dev):
        print(f"  {s:.1%}  {wording}")
