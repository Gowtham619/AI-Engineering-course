"""Solutions for lesson 7.1.

    uv run python tracks/07-search-and-retrieval/lessons/01-information-retrieval-basics/ir_basics_solutions.py
"""
from __future__ import annotations

import math
import random

from aicourse.bm25 import BM25
from aicourse.ireval import Qrels, Run, evaluate, per_query
from aicourse.searchdata import load_benchmark
from ir_basics import bm25_run, pooled_qrels, synonym_analyzer


# 1. Gain functions ----------------------------------------------------------------------------------------------------

def ndcg_linear(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """nDCG with linear gain (grade instead of 2^grade - 1): grade 2 counts twice grade 1, not three times."""
    gain = lambda grades: sum(g / math.log2(i + 1) for i, g in enumerate(grades, start=1))
    ideal = gain(sorted(relevant.values(), reverse=True)[:k])
    return gain([relevant.get(d, 0) for d in ranked[:k]]) / ideal if ideal else 0.0


# 2. An interval for a mean over queries --------------------------------------------------------------------------------

def bootstrap_interval(values: list[float], n_resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n_resamples))
    return means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1]


# 3. Pool depth -----------------------------------------------------------------------------------------------------------

def pooling_bias(full: Qrels, pool_from: Run, other: Run, depths=(1, 3, 10, 50)) -> list[tuple[int, float, float]]:
    """(depth, measured gap other - pooling system, true gap) as the judging pool deepens."""
    true_gap = evaluate(other, full, 10)["ndcg@10"] - evaluate(pool_from, full, 10)["ndcg@10"]
    rows = []
    for depth in depths:
        pool = pooled_qrels(full, [pool_from], depth)
        rows.append((depth, evaluate(other, pool, 10)["ndcg@10"] - evaluate(pool_from, pool, 10)["ndcg@10"], true_gap))
    return rows


# 4. Do metrics agree on which system is better? ----------------------------------------------------------------------------

def kendall_tau(a: list[float], b: list[float]) -> float:
    pairs = [(i, j) for i in range(len(a)) for j in range(i + 1, len(a))]
    agree = sum(math.copysign(1, a[i] - a[j]) == math.copysign(1, b[i] - b[j]) for i, j in pairs)
    return (2 * agree - len(pairs)) / len(pairs)


def metric_agreement(bench, queries) -> dict[str, float]:
    """Rank a family of BM25 settings by each metric; how similar are the orderings to nDCG's?"""
    systems = [BM25(k1=k1, b=b).add_all(bench.docs).run(queries) for k1 in (0.5, 1.2, 2.0) for b in (0.0, 0.5, 1.0)]
    scores = [evaluate(run, bench.qrels, 10, [q for q, _ in queries]) for run in systems]
    reference = [s["ndcg@10"] for s in scores]
    return {name: kendall_tau(reference, [s[name] for s in scores]) for name in ("mrr@10", "p@10", "map@10")}


if __name__ == "__main__":
    bench = load_benchmark()
    test = bench.queries["test"]
    ids = [q for q, _ in test]
    bm25, synonyms = bm25_run(bench, test), bm25_run(bench, test, synonym_analyzer)
    for name, run in (("BM25", bm25), ("BM25 + synonyms", synonyms)):
        values = [s["ndcg@10"] for s in per_query(run, {q: bench.qrels[q] for q in ids}).values()]
        low, high = bootstrap_interval(values)
        linear = sum(ndcg_linear(run[q], bench.qrels[q], 10) for q in ids) / len(ids)
        print(f"{name:16} nDCG@10 {sum(values) / len(values):.3f} [{low:.3f}, {high:.3f}], linear gain {linear:.3f}")
    print("\npool depth, measured gap, true gap:")
    for depth, measured, true in pooling_bias({q: bench.qrels[q] for q in ids}, bm25, synonyms):
        print(f"  {depth:>3}  {measured:+.3f}  {true:+.3f}")
    print("\nagreement with nDCG@10 over nine BM25 settings (Kendall tau):", metric_agreement(bench, bench.queries["dev"]))
