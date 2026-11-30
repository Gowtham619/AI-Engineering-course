"""Solutions for lesson 7.5.

    uv run python tracks/07-search-and-retrieval/lessons/05-vector-search/vector_search_solutions.py
"""
from __future__ import annotations

import numpy as np

from aicourse.embedder import CourseEmbedder
from aicourse.ireval import evaluate
from aicourse.searchdata import load_benchmark
from vector_search import IVF, clustered_vectors, exact_top_k, neighbour_recall


# 1. The cheapest setting that meets a target --------------------------------------------------------------------------

def cheapest_nprobe(index: IVF, queries: np.ndarray, truth: np.ndarray, target: float,
                    options=(1, 2, 4, 8, 16, 32, 64, 128)) -> tuple[int, float] | None:
    for nprobe in options:
        recall = neighbour_recall([index.search(q, truth.shape[1], nprobe) for q in queries], truth)
        if recall >= target:
            return nprobe, recall
    return None


# 2. Memory at scale ---------------------------------------------------------------------------------------------------

def memory_gb(n: int, dim: int, representation: str) -> float:
    per_vector = {"float32": 4 * dim, "float16": 2 * dim, "int8": dim, "binary": dim / 8, "pq16": 16}[representation]
    return n * per_vector / 1e9


# 3. Shorter vectors -----------------------------------------------------------------------------------------------------

def truncation_quality(dims=(128, 64, 32, 16)) -> list[tuple[int, float]]:
    """Keep only the first d dimensions and renormalize. Models trained for it (Matryoshka representation
    learning) degrade gracefully; a model not trained for it usually does not."""
    bench, model = load_benchmark(), CourseEmbedder.load()
    ids, test = list(bench.docs), bench.queries["test"]
    docs, queries = model.encode(list(bench.docs.values())), model.encode([t for _, t in test])
    rows = []
    for d in dims:
        dv = docs[:, :d] / np.linalg.norm(docs[:, :d], axis=1, keepdims=True)
        qv = queries[:, :d] / np.linalg.norm(queries[:, :d], axis=1, keepdims=True)
        run = {q: [ids[j] for j in row] for (q, _), row in zip(test, exact_top_k(qv, dv, 10))}
        rows.append((d, evaluate(run, bench.qrels, 10, [q for q, _ in test])["ndcg@10"]))
    return rows


if __name__ == "__main__":
    data = clustered_vectors(100_000, 128)
    probes = clustered_vectors(200, 128, seed=1)
    truth = exact_top_k(probes, data, 10)
    ivf = IVF(data, 256)
    for target in (0.8, 0.9, 0.95, 0.99):
        print(f"recall {target}: cheapest nprobe {cheapest_nprobe(ivf, probes, truth, target)}")
    for rep in ("float32", "float16", "int8", "binary", "pq16"):
        print(f"100 million 768-dimensional vectors as {rep:7}: {memory_gb(100_000_000, 768, rep):7.1f} GB")
    print("truncating the course model's vectors:", [(d, round(s, 3)) for d, s in truncation_quality()])
