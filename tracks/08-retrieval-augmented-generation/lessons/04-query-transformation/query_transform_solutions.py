"""Solutions for lesson 8.4.

    uv run python tracks/08-retrieval-augmented-generation/lessons/04-query-transformation/query_transform_solutions.py
"""
from __future__ import annotations

import math

from aicourse.docset import load_docset
from aicourse.rag import supports_found
from aicourse.reader import SimReader
from query_transform import K, baseline_run, build, decomposed_run, evaluate, hyde_search, iterative_run


# 1. Is HyDE's gain real? ------------------------------------------------------------------------------------------------

def paired_hits(questions, search_a, search_b, k: int) -> tuple[int, int]:
    """(questions only A finds, questions only B finds) at rank k."""
    a = [supports_found(q, search_a(q.text, k)) == 1 for q in questions]
    b = [supports_found(q, search_b(q.text, k)) == 1 for q in questions]
    return sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))


def sign_test(only_a: int, only_b: int) -> float:
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# 2. A router: pick the transformation by question type ---------------------------------------------------------------------

def route(question: str) -> str:
    """Prompt: "Classify the question: comparison, multi-hop (refers to a product only through another one), or
    simple." Stand-in: keyword rules. A wrong route costs accuracy, so measure the router on its own too."""
    lowered = question.lower()
    if "heavier" in lowered or " or the " in lowered:
        return "compare"
    if "same charger as" in lowered or "the product that" in lowered:
        return "multi"
    return "simple"


def routed_run(question, retriever, llm, k: int = K):
    return {"compare": decomposed_run, "multi": iterative_run, "simple": baseline_run}[route(question)](question, retriever, llm, k)


if __name__ == "__main__":
    docset = load_docset()
    retriever, llm = build(docset), SimReader()
    singles = [q for q in docset.questions if q.kind == "single"]
    only_q, only_hyde = paired_hits(singles, retriever.search, lambda t, k: hyde_search(retriever, t, llm, k), 1)
    print(f"HyDE recall@1 on {len(singles)} single-fact questions: question alone wins {only_q}, "
          f"with hypothetical answer wins {only_hyde}, sign test p = {sign_test(only_q, only_hyde):.3f}")

    expected = {"compare": "compare", "multi": "multi", "single": "simple", "unanswerable": "simple"}
    accuracy = sum(route(q.text) == expected[q.kind] for q in docset.questions) / len(docset.questions)
    print(f"router accuracy on all {len(docset.questions)} questions: {accuracy:.2f}")
    print(f"\n{'pipeline':12} {'all':>5} {'single':>7} {'multi':>6} {'compare':>8} {'unanswerable':>13} {'calls':>6}")
    for label, pipeline in (("baseline", baseline_run), ("routed", routed_run)):
        r = evaluate(docset.questions, pipeline, retriever, llm)
        print(f"{label:12} {r['all']['accuracy']:>5.2f} {r['single']['accuracy']:>7.2f} {r['multi']['accuracy']:>6.2f} "
              f"{r['compare']['accuracy']:>8.2f} {r['unanswerable']['accuracy']:>13.2f} {r['calls']:>6.2f}")
