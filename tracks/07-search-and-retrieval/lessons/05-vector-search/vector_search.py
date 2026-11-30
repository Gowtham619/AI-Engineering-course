"""Lesson 7.5: finding the nearest vectors fast, and in less memory, without losing what matters.

    uv run python tracks/07-search-and-retrieval/lessons/05-vector-search/vector_search.py

Part 1 compresses the benchmark's real embeddings (from the course embedding
model) and measures the effect on search quality, not just on neighbours.
Part 2 measures exact search, IVF and IVF-PQ on 100,000 vectors.
Lesson 2.10 built the graph method (HNSW-style); this lesson covers its settings.
"""
from __future__ import annotations

import time

import numpy as np

from aicourse.embedder import CourseEmbedder
from aicourse.ireval import evaluate
from aicourse.searchdata import load_benchmark


# --- Exact search ---------------------------------------------------------------------------------------------------

def exact_top_k(queries: np.ndarray, vectors: np.ndarray, k: int) -> np.ndarray:
    """Inner product with unit vectors is cosine similarity. argpartition finds the top k without a full sort."""
    scores = queries @ vectors.T
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def neighbour_recall(found: np.ndarray, truth: np.ndarray) -> float:
    """Share of the true top-k neighbours that were found: how ANN indexes are usually reported."""
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


# --- Compressing vectors --------------------------------------------------------------------------------------------------

class ScalarInt8:
    """Each dimension mapped to 0..255 by its own minimum and maximum: 4x smaller than float32."""

    def __init__(self, vectors: np.ndarray) -> None:
        self.low, self.high = vectors.min(axis=0), vectors.max(axis=0)
        self.codes = self.quantize(vectors)

    def quantize(self, v: np.ndarray) -> np.ndarray:
        return np.clip(np.round((v - self.low) / (self.high - self.low) * 255), 0, 255).astype(np.uint8)

    def decode(self) -> np.ndarray:
        return self.codes.astype(np.float32) / 255 * (self.high - self.low) + self.low

    def bytes_per_vector(self) -> int:
        return self.codes.shape[1]


class Binary:
    """One bit per dimension, the sign: 32x smaller. Similarity is counted matching bits (Hamming distance)."""

    def __init__(self, vectors: np.ndarray) -> None:
        self.codes = np.packbits(vectors > 0, axis=1)

    def search(self, queries: np.ndarray, k: int) -> np.ndarray:
        q = np.packbits(queries > 0, axis=1)
        distances = np.unpackbits(q[:, None, :] ^ self.codes[None, :, :], axis=2).sum(axis=2)
        return np.argsort(distances, axis=1, kind="stable")[:, :k]

    def bytes_per_vector(self) -> int:
        return self.codes.shape[1]


def nearest_centroid(data: np.ndarray, centroids: np.ndarray, chunk: int = 20_000) -> np.ndarray:
    """Index of the nearest centroid for every row. |x - c|^2 = |x|^2 - 2 x.c + |c|^2, and |x|^2 does not
    change the argmin, so one matrix product per chunk is enough: memory grows with chunk x k, not n x k x dim."""
    squared = (centroids ** 2).sum(axis=1)
    return np.concatenate([(squared - 2 * part @ centroids.T).argmin(axis=1)
                           for part in np.array_split(data, max(1, len(data) // chunk))])


def kmeans(data: np.ndarray, k: int, iterations: int = 15, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centroids = data[rng.choice(len(data), k, replace=False)].astype(np.float64)
    for _ in range(iterations):
        assignment = nearest_centroid(data, centroids)
        sums = np.zeros_like(centroids)
        np.add.at(sums, assignment, data)
        counts = np.bincount(assignment, minlength=k)
        filled = counts > 0
        centroids[filled] = sums[filled] / counts[filled, None]
    return centroids.astype(np.float32)


class ProductQuantizer:
    """Split each vector into m sub-vectors; replace each by the ID of its nearest of 2^bits centroids, learned
    separately for every subspace. A 128-dimensional vector with m = 16 and 8 bits becomes 16 bytes.
    Queries are not quantized: their distance to every centroid is computed once, then each stored vector's
    score is m table lookups (asymmetric distance computation)."""

    def __init__(self, vectors: np.ndarray, m: int = 16, bits: int = 8, seed: int = 0) -> None:
        self.m, self.k = m, 2 ** bits
        self.sub = vectors.shape[1] // m
        self.centroids = [kmeans(vectors[:, i * self.sub:(i + 1) * self.sub], min(self.k, len(vectors)), seed=seed)
                          for i in range(m)]
        self.codes = self.encode(vectors)

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        codes = np.zeros((len(vectors), self.m), dtype=np.uint8 if self.k <= 256 else np.uint16)
        for i, c in enumerate(self.centroids):
            codes[:, i] = nearest_centroid(vectors[:, i * self.sub:(i + 1) * self.sub], c)
        return codes

    def scores(self, queries: np.ndarray, codes: np.ndarray | None = None) -> np.ndarray:
        codes = self.codes if codes is None else codes
        tables = [queries[:, i * self.sub:(i + 1) * self.sub] @ c.T for i, c in enumerate(self.centroids)]
        return sum(tables[i][:, codes[:, i]] for i in range(self.m))

    def bytes_per_vector(self) -> int:
        return self.m * (1 if self.k <= 256 else 2)


def rescore(candidates: np.ndarray, queries: np.ndarray, vectors: np.ndarray, k: int) -> np.ndarray:
    """Re-rank a compressed index's shortlist with the full-precision vectors, kept on disk or in cheaper memory."""
    out = []
    for q, cand in zip(queries, candidates):
        exact = vectors[cand] @ q
        out.append(cand[np.argsort(-exact)[:k]])
    return np.array(out)


# --- Part 2: indexes for scale ---------------------------------------------------------------------------------------

class IVF:
    """Inverted file: cluster the vectors with k-means; search only the `nprobe` clusters nearest the query.
    Optionally store PQ codes of the residuals instead of the vectors (IVF-PQ)."""

    def __init__(self, vectors: np.ndarray, n_lists: int, pq_m: int | None = None, seed: int = 0) -> None:
        sample = vectors[np.random.default_rng(seed).choice(len(vectors), min(len(vectors), 20 * n_lists), replace=False)]
        self.centroids = kmeans(sample, n_lists, seed=seed)
        self.assignment = nearest_centroid(vectors, self.centroids)
        self.lists = [np.flatnonzero(self.assignment == c) for c in range(n_lists)]
        self.vectors = vectors
        self.pq = None
        if pq_m:
            residuals = vectors - self.centroids[self.assignment]
            self.pq = ProductQuantizer(residuals[np.random.default_rng(seed).choice(len(vectors), min(len(vectors), 5000),
                                                                                    replace=False)], pq_m)
            self.codes = self.pq.encode(residuals)

    def search(self, query: np.ndarray, k: int, nprobe: int) -> np.ndarray:
        nearest = np.argsort(-(self.centroids @ query))[:nprobe]
        candidates = np.concatenate([self.lists[c] for c in nearest])
        if self.pq is None:
            scores = self.vectors[candidates] @ query
        else:
            # score = q . centroid + q . residual, the second from PQ tables
            scores = (self.centroids[self.assignment[candidates]] @ query
                      + self.pq.scores(query[None], self.codes[candidates])[0])
        return candidates[np.argsort(-scores)[:k]]

    def bytes_per_vector(self) -> float:
        return self.pq.bytes_per_vector() + 4 if self.pq else self.vectors.shape[1] * 4 + 4   # + list ID


def clustered_vectors(n: int, dim: int, clusters: int = 200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim))
    data = centres[rng.integers(0, clusters, n)] + rng.normal(scale=0.6, size=(n, dim))
    return (data / np.linalg.norm(data, axis=1, keepdims=True)).astype(np.float32)


def timed(fn, *args) -> tuple[float, object]:
    start = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - start, result


if __name__ == "__main__":
    bench = load_benchmark()
    model = CourseEmbedder.load()
    doc_ids = list(bench.docs)
    docs = model.encode(list(bench.docs.values()))
    test = bench.queries["test"]
    queries = model.encode([t for _, t in test])
    truth = exact_top_k(queries, docs, 10)

    def quality(top: np.ndarray) -> float:
        run = {qid: [doc_ids[j] for j in row] for (qid, _), row in zip(test, top)}
        return evaluate(run, bench.qrels, 10, [q for q, _ in test])["ndcg@10"]

    print(f"part 1: {len(docs)} documents, {docs.shape[1]} dimensions, {len(test)} test queries")
    print(f"{'representation':34} {'bytes':>6} {'neighbour recall@10':>20} {'nDCG@10':>8}")
    rows = [("float32, exact", 4 * docs.shape[1], truth),
            ("float16", 2 * docs.shape[1], exact_top_k(queries, docs.astype(np.float16).astype(np.float32), 10))]
    int8 = ScalarInt8(docs)
    rows.append(("int8 scalar", int8.bytes_per_vector(), exact_top_k(queries, int8.decode(), 10)))
    binary = Binary(docs)
    rows.append(("binary (1 bit per dimension)", binary.bytes_per_vector(), binary.search(queries, 10)))
    rows.append(("binary, top 50 rescored", binary.bytes_per_vector(), rescore(binary.search(queries, 50), queries, docs, 10)))
    pq = ProductQuantizer(docs, m=16, bits=6)
    pq_top = np.argsort(-pq.scores(queries), axis=1)
    rows.append(("PQ, 16 sub-vectors x 6 bits", 12, pq_top[:, :10]))
    rows.append(("PQ, top 50 rescored", 12, rescore(pq_top[:, :50], queries, docs, 10)))
    for label, size, top in rows:
        print(f"{label:34} {size:>6} {neighbour_recall(top, truth):>20.3f} {quality(top):>8.3f}")

    n, dim = 100_000, 128
    data = clustered_vectors(n, dim)
    probes = clustered_vectors(300, dim, seed=1)
    exact_time, exact = timed(exact_top_k, probes, data, 10)
    print(f"\npart 2: {n:,} vectors of {dim} dimensions, 300 queries")
    print(f"exact search: {exact_time / len(probes) * 1000:.2f} ms per query (batched), "
          f"{n * dim * 4 / 1e6:.0f} MB of vectors")
    single, _ = timed(lambda: [exact_top_k(p[None], data, 10) for p in probes[:50]])
    print(f"exact search, one query at a time: {single / 50 * 1000:.2f} ms per query")
    build_time, ivf = timed(IVF, data, 256)
    build_pq, ivfpq = timed(IVF, data, 256, 16)
    print(f"built IVF in {build_time:.1f} s and IVF-PQ in {build_pq:.1f} s")
    print(f"{'index':10} {'nprobe':>6} {'recall@10':>10} {'ms/query':>9} {'bytes/vector':>13}")
    for label, index in (("IVF", ivf), ("IVF-PQ", ivfpq)):
        for nprobe in (1, 4, 16, 64):
            t, found = timed(lambda: [index.search(p, 10, nprobe) for p in probes])   # a probe may hold under 10
            print(f"{label:10} {nprobe:>6} {neighbour_recall(found, exact):>10.3f} {t / len(probes) * 1000:>9.2f} "
                  f"{index.bytes_per_vector():>13.0f}")
    t, found = timed(lambda: [rescore(ivfpq.search(p, 100, 16)[None], p[None], data, 10)[0] for p in probes])
    print(f"IVF-PQ, nprobe 16, top 100 rescored: recall@10 {neighbour_recall(found, exact):.3f}, "
          f"{t / len(probes) * 1000:.2f} ms per query")
