"""Lesson 7.7: hybrid search. Combine keyword and embedding retrieval so each covers the other's blind spots.

    uv run python tracks/07-search-and-retrieval/lessons/07-hybrid-search/hybrid.py
"""
from __future__ import annotations

import random

import numpy as np

from aicourse.bm25 import BM25
from aicourse.embedder import CourseEmbedder
from aicourse.ireval import evaluate, per_query
from aicourse.searchdata import Benchmark, load_benchmark

Scored = dict[str, list[tuple[str, float]]]          # query id -> [(doc id, score)], best first


# --- The two retrievers --------------------------------------------------------------------------------------------

def keyword_results(bench: Benchmark, queries: list[tuple[str, str]], depth: int = 100) -> Scored:
    index = BM25().add_all(bench.docs)
    return {qid: index.search(text, depth) for qid, text in queries}


def dense_results(bench: Benchmark, queries: list[tuple[str, str]], model: CourseEmbedder,
                  depth: int = 100) -> Scored:
    ids = list(bench.docs)
    scores = model.encode([t for _, t in queries]) @ model.encode(list(bench.docs.values())).T
    out = {}
    for (qid, _), row in zip(queries, scores):
        top = np.argsort(-row)[:depth]
        out[qid] = [(ids[j], float(row[j])) for j in top]
    return out


def as_run(results: Scored, k: int = 100) -> dict[str, list[str]]:
    return {q: [d for d, _ in hits[:k]] for q, hits in results.items()}


# --- Fusion ----------------------------------------------------------------------------------------------------------

def rrf(*result_lists: Scored, k: int = 60, weights: tuple[float, ...] | None = None) -> Scored:
    """Reciprocal rank fusion: score(d) = sum over lists of weight / (k + rank of d). Uses only ranks, so it needs no
    calibration between retrievers whose scores live on different scales. k = 60 is the usual default; equal
    weights are the usual default too, and the experiment shows when that is a mistake."""
    weights = weights or (1.0,) * len(result_lists)
    fused = {}
    for qid in result_lists[0]:
        scores: dict[str, float] = {}
        for weight, results in zip(weights, result_lists):
            for rank, (doc, _) in enumerate(results[qid], start=1):
                scores[doc] = scores.get(doc, 0.0) + weight / (k + rank)
        fused[qid] = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return fused


def normalize(hits: list[tuple[str, float]], method: str) -> dict[str, float]:
    scores = np.array([s for _, s in hits])
    if method == "min-max":
        span = scores.max() - scores.min()
        scaled = (scores - scores.min()) / span if span else np.ones_like(scores)
    elif method == "z-score":
        std = scores.std()
        scaled = (scores - scores.mean()) / std if std else np.zeros_like(scores)
    elif method == "none":
        scaled = scores
    else:
        raise ValueError(method)
    return {d: float(s) for (d, _), s in zip(hits, scaled)}


def weighted(keyword: Scored, dense: Scored, alpha: float, method: str = "min-max") -> Scored:
    """Convex combination: alpha x dense + (1 - alpha) x keyword, after normalizing each list's scores.
    A document missing from one list gets that list's lowest normalized score."""
    fused = {}
    for qid in keyword:
        kw, dn = normalize(keyword[qid], method), normalize(dense[qid], method)
        floor_kw, floor_dn = min(kw.values(), default=0.0), min(dn.values(), default=0.0)
        docs = set(kw) | set(dn)
        scores = {d: alpha * dn.get(d, floor_dn) + (1 - alpha) * kw.get(d, floor_kw) for d in docs}
        fused[qid] = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return fused


# --- Measuring --------------------------------------------------------------------------------------------------------

def by_type(bench: Benchmark, results: Scored, queries: list[tuple[str, str]]) -> dict[str, float]:
    run = as_run(results)
    out = {"all": evaluate(run, bench.qrels, 10, [q for q, _ in queries])["ndcg@10"]}
    for kind in ("keyword", "paraphrase", "code"):
        out[kind] = evaluate(run, bench.qrels, 10, [q for q, _ in queries if bench.query_types[q] == kind])["ndcg@10"]
    return out


def tune_alpha(bench: Benchmark, keyword: Scored, dense: Scored, queries: list[tuple[str, str]], method: str,
               grid=tuple(np.round(np.arange(0, 1.01, 0.1), 2))) -> tuple[float, float]:
    scores = [(by_type(bench, weighted(keyword, dense, a, method), queries)["all"], a) for a in grid]
    best_score, best_alpha = max(scores)
    return float(best_alpha), best_score


def randomization_test(a: list[float], b: list[float], trials: int = 5000, seed: int = 0) -> float:
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    extreme = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12 for _ in range(trials))
    return (extreme + 1) / (trials + 1)


if __name__ == "__main__":
    bench, model = load_benchmark(), CourseEmbedder.load()
    dev, test = bench.queries["dev"], bench.queries["test"]
    kw_dev, dn_dev = keyword_results(bench, dev), dense_results(bench, dev, model)
    kw, dn = keyword_results(bench, test), dense_results(bench, test, model)

    tuned = {m: tune_alpha(bench, kw_dev, dn_dev, dev, m) for m in ("min-max", "z-score", "none")}
    for m, (alpha, score) in tuned.items():
        print(f"{m:8} normalization: best alpha on dev {alpha:.1f} (dev nDCG@10 {score:.3f})")

    rrf_grid = [(by_type(bench, rrf(kw_dev, dn_dev, weights=(w, 1.0)), dev)["all"], w)
                for w in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05)]
    rrf_score, rrf_weight = max(rrf_grid)
    print(f"weighted RRF: best BM25 weight on dev {rrf_weight} (dev nDCG@10 {rrf_score:.3f})")
    systems = {"BM25": kw, "embeddings": dn, "RRF (k = 60)": rrf(kw, dn),
               f"RRF, BM25 weight {rrf_weight}": rrf(kw, dn, weights=(rrf_weight, 1.0))}
    for m in ("min-max", "z-score", "none"):
        systems[f"weighted, {m}, alpha {tuned[m][0]:.1f}"] = weighted(kw, dn, tuned[m][0], m)
    print(f"\nnDCG@10 on {len(test)} test queries:")
    print(f"{'system':34} {'all':>6} {'keyword':>8} {'paraphrase':>11} {'code':>6}")
    for label, results in systems.items():
        r = by_type(bench, results, test)
        print(f"{label:34} {r['all']:>6.3f} {r['keyword']:>8.3f} {r['paraphrase']:>11.3f} {r['code']:>6.3f}")

    qrels = {q: bench.qrels[q] for q, _ in test}
    per = {label: [s["ndcg@10"] for s in per_query(as_run(results), qrels).values()] for label, results in systems.items()}
    best_hybrid = max((label for label in systems if label not in ("BM25", "embeddings")),
                      key=lambda label: sum(per[label]))
    for label in (best_hybrid, f"RRF, BM25 weight {rrf_weight}", "RRF (k = 60)"):
        diff = (sum(per[label]) - sum(per["embeddings"])) / len(per[label])
        print(f"{label} vs embeddings alone: {diff:+.3f}, p = {randomization_test(per['embeddings'], per[label]):.4f}")
    print(f"\nscore scales: BM25 top scores around {np.mean([h[0][1] for h in kw.values()]):.1f}, "
          f"cosine top scores around {np.mean([h[0][1] for h in dn.values()]):.2f}")
