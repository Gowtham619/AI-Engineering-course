"""Solutions for lesson 8.1.

    uv run python tracks/08-retrieval-augmented-generation/lessons/01-rag-architecture/rag_basics_solutions.py
"""
from __future__ import annotations

from collections import Counter

from aicourse.docset import load_docset
from aicourse.llm import estimate_tokens
from aicourse.rag import answer, supports_found
from aicourse.reader import answer_correct, SimReader
from rag_basics import build_index


# 1. Where does each failure come from? --------------------------------------------------------------------------

def failure_attribution(docset, index, llm, k: int = 5) -> Counter:
    """Classify every question: correct; retrieval miss (a supporting section was not retrieved); reader error
    (everything needed was retrieved, the answer was still wrong)."""
    outcome = Counter()
    for q in docset.questions:
        reply, used = answer(q.text, index, llm, k)
        if answer_correct(reply, q.answer):
            outcome["correct"] += 1
        elif supports_found(q, used) < 1.0:
            outcome["retrieval miss"] += 1
        else:
            outcome["reader error"] += 1
    return outcome


# 2. What does an answer cost? ------------------------------------------------------------------------------------

def cost_per_answer(prompt_tokens: float, answer_tokens: float, input_price: float, output_price: float) -> float:
    return (prompt_tokens * input_price + answer_tokens * output_price) / 1e6


if __name__ == "__main__":
    docset, llm = load_docset(), SimReader()
    index = build_index(docset)
    for k in (3, 5, 10):
        print(f"top {k:>2}: {dict(failure_attribution(docset, index, llm, k))}")
    q = docset.questions[0]
    _, used = answer(q.text, index, llm, 10)
    tokens = 150 + sum(estimate_tokens(c.text) for c in used)
    print(f"\na top-10 prompt is about {tokens} tokens: ${cost_per_answer(tokens, 40, 4.0, 20.0):.4f} per answer at $4/$20, "
          f"${cost_per_answer(tokens, 40, 4.0, 20.0) * 1_000_000:,.0f} per million answers")
