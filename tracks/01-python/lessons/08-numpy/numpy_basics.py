"""Lesson 1.8: NumPy for the operations AI code does all day.

    uv run python tracks/01-python/lessons/08-numpy/numpy_basics.py
"""
from __future__ import annotations

import math
import time

import numpy as np


def cosine_loop(a: list[float], b: list[float]) -> float:
    """Cosine similarity in pure Python, for comparison."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def normalize_rows(x: np.ndarray) -> np.ndarray:
    """Scale each row to length 1. Rows of zeros stay zero.

    x has shape (n, d). The norms have shape (n, 1), so the division
    broadcasts: every row is divided by its own norm.
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """All pairwise cosine similarities: shape (n, d) and (m, d) -> (n, m).

    Once rows have length 1, cosine similarity is just the dot product, and one
    matrix multiplication computes every pair.
    """
    return normalize_rows(a) @ normalize_rows(b).T


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, best first.

    argpartition finds the top k without sorting everything, then only those
    k are sorted.
    """
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int)
    candidates = np.argpartition(scores, -k)[-k:]
    return candidates[np.argsort(scores[candidates])[::-1]]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Turn scores into probabilities that sum to 1 along `axis`.

    Subtracting the maximum first does not change the result but prevents
    overflow in exp() for large scores.
    """
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def search(query: np.ndarray, documents: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """A complete vector search: (index, similarity) of the k nearest documents."""
    scores = cosine_similarity_matrix(query[None, :], documents)[0]
    return [(int(i), float(scores[i])) for i in top_k(scores, k)]


def demo() -> None:
    rng = np.random.default_rng(0)
    documents = rng.normal(size=(20_000, 384))
    query = rng.normal(size=384)

    start = time.perf_counter()
    q = query.tolist()
    loop_scores = [cosine_loop(q, row) for row in documents[:2_000].tolist()]
    loop_seconds = (time.perf_counter() - start) * 10  # scaled from 2,000 rows to 20,000

    start = time.perf_counter()
    scores = cosine_similarity_matrix(query[None, :], documents)[0]
    numpy_seconds = time.perf_counter() - start

    assert np.allclose(loop_scores, scores[:2_000])
    print(f"20,000 documents x 384 dimensions")
    print(f"pure Python loop: {loop_seconds:.2f}s (estimated)")
    print(f"NumPy:            {numpy_seconds:.4f}s  ({loop_seconds / numpy_seconds:.0f}x faster)")
    print(f"top 3: {search(query, documents)}")


if __name__ == "__main__":
    demo()
