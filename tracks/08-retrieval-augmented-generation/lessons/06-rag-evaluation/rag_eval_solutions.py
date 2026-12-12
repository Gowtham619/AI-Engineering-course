"""Solutions for lesson 8.6.

    uv run python tracks/08-retrieval-augmented-generation/lessons/06-rag-evaluation/rag_eval_solutions.py
"""
from __future__ import annotations

import random
from collections import Counter

from aicourse.docset import load_docset
from aicourse.rag import Retriever, guide_chunks
from aicourse.reader import SimReader
from rag_eval import Record, context_recall, correctness, paired_bootstrap, run_pipeline


# 1. How many questions do you need? ------------------------------------------------------------------------------------

def power(a: list[float], b: list[float], n: int, trials: int = 200, seed: int = 0) -> float:
    """Share of random n-question test sets on which B's advantage over A is significant (p < 0.05)."""
    rng = random.Random(seed)
    hits = 0
    for t in range(trials):
        idx = rng.sample(range(len(a)), n)
        hits += paired_bootstrap([a[i] for i in idx], [b[i] for i in idx], n=300, seed=t) < 0.05
    return hits / trials


# 2. Why did each question fail? --------------------------------------------------------------------------------------------

def diagnose(r: Record) -> str:
    if correctness(r):
        return "correct"
    if r.gold is None:
        return "answered an unanswerable question"
    recall = context_recall(r)
    if r.reply.startswith("I don't know"):
        return "refused, support retrieved" if recall == 1 else "refused, support missing"
    return "wrong answer, support retrieved" if recall == 1 else "wrong answer, support missing"


if __name__ == "__main__":
    docset = load_docset()
    retriever, llm = Retriever(guide_chunks(docset)), SimReader()
    a = [correctness(r) for r in run_pipeline(docset.questions, retriever, llm, 3)]
    b = [correctness(r) for r in run_pipeline(docset.questions, retriever, llm, 5)]
    print(f"k=3 {sum(a) / len(a):.3f} vs k=5 {sum(b) / len(b):.3f}: chance a test set of n questions shows k=5 significantly better")
    for n in (25, 50, 100):
        print(f"  n={n:<4} {power(a, b, n):.2f}")
    print(f"  (the full set of {len(a)}: p = {paired_bootstrap(a, b):.3f}, a single draw)")
    print("\nfailure diagnosis at k=5, by question kind:")
    records = run_pipeline(docset.questions, retriever, llm, 5)
    for kind in ("single", "multi", "compare", "unanswerable"):
        print(f"  {kind:13} {dict(Counter(diagnose(r) for r in records if r.kind == kind))}")
