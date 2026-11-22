"""Solutions for lesson 6.5.

    uv run python tracks/06-prompt-and-context-engineering/lessons/05-context-engineering/context_builder_solutions.py
"""
from __future__ import annotations

from aicourse.llm import estimate_tokens
from context_builder import Ranker, make_corpus, render_context


# 1. How many documents? -------------------------------------------------------------------------------------------

def recall_at_k(ks=(1, 2, 3, 5, 10)) -> list[tuple[int, float, float]]:
    """(k, share of questions whose answer is in the top k, mean tokens of the top k)."""
    docs, questions = make_corpus()
    ranker = Ranker(docs)
    rows = []
    for k in ks:
        top = [ranker.rank(q.text)[:k] for q in questions]
        hit = sum(q.doc_id in [d.id for d in t] for q, t in zip(questions, top)) / len(questions)
        rows.append((k, hit, sum(estimate_tokens(render_context(t)) for t in top) / len(top)))
    return rows


# 2. When does caching pay? ----------------------------------------------------------------------------------------------

def break_even_reuses(write_price: float = 1.25, read_price: float = 0.1) -> float:
    """How many later requests must reuse a cached prefix before caching beats not caching.
    Caching costs (write - 1) extra once and saves (1 - read) on every reuse."""
    return (write_price - 1) / (1 - read_price)


# 3. Divide the window ------------------------------------------------------------------------------------------------------

def allocate(window: int, fixed: dict[str, int], output_reserve: int, shares: dict[str, float]) -> dict[str, int]:
    """Split a context window: fixed parts (system prompt, tools) first, then the reply's reserve,
    then what is left, divided by share between flexible parts (documents, history)."""
    left = window - sum(fixed.values()) - output_reserve
    if left < 0:
        raise ValueError(f"fixed parts and output reserve exceed the window by {-left} tokens")
    total = sum(shares.values())
    flexible = {name: int(left * share / total) for name, share in shares.items()}
    return {**fixed, "output": output_reserve, **flexible}


if __name__ == "__main__":
    print("k  answer in top k  tokens")
    for k, hit, tokens in recall_at_k():
        print(f"{k:<3}{hit:>15.0%} {tokens:>7.0f}")
    print(f"\ncaching pays after {break_even_reuses():.2f} reuses at the 5-minute price "
          f"and {break_even_reuses(2.0):.2f} at the 1-hour price")
    print(allocate(200_000, {"system": 3000, "tools": 2000}, 16_000, {"documents": 0.6, "history": 0.4}))
