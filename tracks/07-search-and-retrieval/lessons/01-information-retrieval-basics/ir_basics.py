"""Lesson 7.1: measuring search. The metrics are in src/aicourse/ireval.py; this file uses them.

    uv run python tracks/07-search-and-retrieval/lessons/01-information-retrieval-basics/ir_basics.py
"""
from __future__ import annotations

import random

from aicourse.bm25 import BM25, simple_analyzer
from aicourse.ireval import Qrels, Run, evaluate, ndcg_at_k, per_query
from aicourse.searchdata import TOPICS, Benchmark, load_benchmark


# --- Systems to compare ------------------------------------------------------------------------------------------

def random_run(bench: Benchmark, query_ids: list[str], k: int = 100, seed: int = 0) -> Run:
    rng = random.Random(seed)
    docs = list(bench.docs)
    return {q: rng.sample(docs, k) for q in query_ids}


def oracle_run(bench: Benchmark, query_ids: list[str]) -> Run:
    """The best possible ranking: judged documents by grade. The ceiling for every metric."""
    return {q: sorted(bench.qrels[q], key=lambda d: -bench.qrels[q][d]) for q in query_ids}


def synonym_analyzer(text: str) -> list[str]:
    """BM25 with a hand-made thesaurus: every phrasing of a topic also emits the topic's name.
    A different system from plain BM25, used to show how judgement pooling can be unfair."""
    terms = simple_analyzer(text)
    lowered = " ".join(terms)
    for topic, (phrases, _) in TOPICS.items():
        if any(" ".join(simple_analyzer(p)) in lowered for p in phrases):
            terms.append(f"topic_{topic}")
    return terms


def bm25_run(bench: Benchmark, queries: list[tuple[str, str]], analyzer=simple_analyzer) -> Run:
    return BM25(analyzer=analyzer).add_all(bench.docs).run(queries)


# --- Comparing two systems fairly ------------------------------------------------------------------------------------

def randomization_test(a: list[float], b: list[float], trials: int = 5000, seed: int = 0) -> float:
    """Two-sided paired randomization test on per-query scores. Under the null hypothesis the system labels
    are exchangeable within each query, so randomly swap them and see how often the mean difference is
    at least as large as the one observed."""
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    extreme = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12 for _ in range(trials))
    return (extreme + 1) / (trials + 1)


# --- Incomplete judgements -------------------------------------------------------------------------------------------

def pooled_qrels(full: Qrels, runs: list[Run], depth: int) -> Qrels:
    """What an assessor would have judged: only documents in the top `depth` of the pooled systems.
    Anything else is unjudged, and standard metrics count it as not relevant."""
    pooled = {}
    for q, judged in full.items():
        seen = {d for run in runs for d in run.get(q, [])[:depth]}
        pooled[q] = {d: g for d, g in judged.items() if d in seen}
    return pooled


def judged_fraction(run: Run, qrels: Qrels, judged_pool: dict[str, set[str]], k: int = 10) -> float:
    """Share of the top k that was ever judged: low values warn that the score may be unfair."""
    total = sum(len(run[q][:k]) for q in qrels)
    return sum(d in judged_pool[q] for q in qrels for d in run[q][:k]) / total


if __name__ == "__main__":
    print("worked example: one query, two relevant documents (grades 2 and 1)")
    relevant = {"d1": 2, "d4": 1}
    for ranking in (["d1", "d4", "d2", "d3", "d5"], ["d2", "d1", "d3", "d4", "d5"], ["d2", "d3", "d5", "d4", "d1"]):
        print(f"  {ranking}: nDCG@5 {ndcg_at_k(ranking, relevant, 5):.3f}")

    bench = load_benchmark()
    test = bench.queries["test"]
    ids = [q for q, _ in test]
    runs = {"random": random_run(bench, ids), "BM25": bm25_run(bench, test),
            "BM25 + synonyms": bm25_run(bench, test, synonym_analyzer), "oracle": oracle_run(bench, ids)}
    print(f"\n{len(bench.docs)} documents, {len(test)} test queries")
    print(f"{'system':16} {'nDCG@10':>8} {'MRR@10':>7} {'answer R@10':>12} {'P@10':>6}")
    for name, run in runs.items():
        m = evaluate(run, bench.qrels, 10, ids)
        print(f"{name:16} {m['ndcg@10']:>8.3f} {m['mrr@10']:>7.3f} {m['answer_recall@10']:>12.3f} {m['p@10']:>6.3f}")

    print("\nnDCG@10 by query type:")
    for kind in ("keyword", "paraphrase", "code"):
        chosen = [q for q in ids if bench.query_types[q] == kind]
        row = "  ".join(f"{name} {evaluate(runs[name], bench.qrels, 10, chosen)['ndcg@10']:.3f}"
                        for name in ("BM25", "BM25 + synonyms"))
        print(f"  {kind:11} {row}")

    a = [s["ndcg@10"] for s in per_query(runs["BM25"], {q: bench.qrels[q] for q in ids}).values()]
    b = [s["ndcg@10"] for s in per_query(runs["BM25 + synonyms"], {q: bench.qrels[q] for q in ids}).values()]
    print(f"\nBM25 + synonyms vs BM25: mean difference {sum(b) / len(b) - sum(a) / len(a):+.3f}, "
          f"randomization test p = {randomization_test(a, b):.4f}")
    small = random.Random(1).sample(range(len(ids)), 20)
    print(f"the same comparison on 20 random queries: p = {randomization_test([a[i] for i in small], [b[i] for i in small]):.3f}")

    full = {q: bench.qrels[q] for q in ids}
    print("\njudgements pooled from BM25 only, to depth 10:")
    pool = pooled_qrels(full, [runs["BM25"]], 10)
    seen = {q: {d for d in runs["BM25"][q][:10]} for q in ids}
    for name in ("BM25", "BM25 + synonyms"):
        true_score = evaluate(runs[name], full, 10, ids)["ndcg@10"]
        pooled_score = evaluate(runs[name], pool, 10, ids)["ndcg@10"]
        print(f"  {name:16} true nDCG@10 {true_score:.3f}, with pooled judgements {pooled_score:.3f}, "
              f"top 10 judged {judged_fraction(runs[name], full, seen):.0%}")
