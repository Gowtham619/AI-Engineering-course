"""Solutions for lesson 8.3.

    uv run python tracks/08-retrieval-augmented-generation/lessons/03-chunking-strategies/chunking_solutions.py
"""
from __future__ import annotations

import math

from aicourse.docset import load_docset
from aicourse.llm import estimate_tokens
from aicourse.rag import Retriever, answer
from aicourse.reader import SimReader, answer_correct
from chunking import fixed, recursive


# 1. Chunk size at a fixed budget ------------------------------------------------------------------------------------

def size_sweep(docset, sizes=(100, 200, 300, 500, 800), budget: int = 200) -> list[tuple[int, int, float]]:
    rows = []
    for size in sizes:
        chunks = [c for g in docset.guides.values() for c in recursive(g, size)]
        k = budget_k(chunks, budget)
        rows.append((size, k, per_question_accuracy(docset, chunks, k)[1]))
    return rows


def budget_k(chunks, budget: int = 200) -> int:
    """The same rule as the lesson: the most chunks that fit the budget on average."""
    return max(1, int(budget // (sum(estimate_tokens(c.text) for c in chunks) / len(chunks))))


# 2. Is one chunker really better than another? ---------------------------------------------------------------------------

def per_question_accuracy(docset, chunks, k: int) -> tuple[list[bool], float]:
    retriever, llm = Retriever(chunks), SimReader()
    outcomes = [answer_correct(answer(q.text, retriever, llm, k)[0], q.answer) for q in docset.questions]
    return outcomes, sum(outcomes) / len(outcomes)


def mcnemar(a: list[bool], b: list[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


if __name__ == "__main__":
    docset = load_docset()
    print("recursive chunk size (characters), k at a 200-token budget, accuracy:")
    for size, k, accuracy in size_sweep(docset):
        print(f"  {size:>4}  k={k:<3} {accuracy:.2f}")
    guides = list(docset.guides.values())
    runs = {}
    for label, chunker in (("fixed 300", lambda g: fixed(g, 300)), ("fixed 300 with overlap", lambda g: fixed(g, 300, 60)),
                           ("recursive", lambda g: recursive(g, 300))):
        chunks = [c for g in guides for c in chunker(g)]
        runs[label] = per_question_accuracy(docset, chunks, budget_k(chunks))
    (a, acc_a), (b, acc_b), (c, acc_c) = runs.values()
    print(f"\nfixed 300 ({acc_a:.2f}) vs fixed 300 with overlap ({acc_b:.2f}): McNemar p = {mcnemar(a, b):.3f}")
    print(f"fixed 300 with overlap ({acc_b:.2f}) vs recursive ({acc_c:.2f}): McNemar p = {mcnemar(b, c):.3f}")
