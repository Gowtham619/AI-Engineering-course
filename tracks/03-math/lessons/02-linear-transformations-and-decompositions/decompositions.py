"""Lesson 3.2: eigenvectors, the singular value decomposition and PCA."""
from __future__ import annotations

import numpy as np


def power_iteration(matrix: np.ndarray, steps: int = 200, seed: int = 0) -> tuple[float, np.ndarray]:
    """The largest eigenvalue of a square matrix and its eigenvector.

    Multiply any vector by the matrix again and again: the part pointing
    along the dominant eigenvector grows fastest and takes over.
    """
    v = np.random.default_rng(seed).normal(size=matrix.shape[0])
    for _ in range(steps):
        v = matrix @ v
        v /= np.linalg.norm(v)
    return float(v @ matrix @ v), v


def low_rank_approximation(matrix: np.ndarray, k: int) -> np.ndarray:
    """The best rank-k approximation of a matrix: keep the k largest singular values.

    matrix = U @ diag(S) @ Vt. Dropping the small singular values drops the
    directions that contribute least.
    """
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return (u[:, :k] * s[:k]) @ vt[:k]


def reconstruction_error(matrix: np.ndarray, approximation: np.ndarray) -> float:
    """Frobenius norm of the difference: the square root of the summed squared errors."""
    return float(np.linalg.norm(matrix - approximation))


class PCA:
    """Principal component analysis via the SVD.

    Finds the directions along which the data varies most and re-expresses
    each row by its coordinates along the first few of them.
    """

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components

    def fit(self, x: np.ndarray) -> PCA:
        self.mean_ = x.mean(axis=0)
        centred = x - self.mean_                       # PCA is about variation around the mean
        _, s, vt = np.linalg.svd(centred, full_matrices=False)
        self.components_ = vt[:self.n_components]      # rows: the principal directions
        variance = s ** 2 / (len(x) - 1)               # variance of the data along each direction
        self.explained_variance_ = variance[:self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / variance.sum()
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Coordinates of each row along the principal directions: (n, n_components)."""
        return (x - self.mean_) @ self.components_.T

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        """Back to the original space. Whatever the dropped directions held is lost."""
        return z @ self.components_ + self.mean_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def lora_update(weight: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """LoRA: instead of changing a big weight matrix directly, learn a low-rank
    correction b @ a and add it. weight: (out, in). b: (out, r). a: (r, in)."""
    return weight + scale * (b @ a)
