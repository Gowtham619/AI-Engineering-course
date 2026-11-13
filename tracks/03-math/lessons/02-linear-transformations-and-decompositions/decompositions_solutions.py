"""Solutions to the coding exercises for lesson 3.2."""
from __future__ import annotations

import numpy as np


def components_for_variance(x: np.ndarray, threshold: float) -> int:
    """Exercise 1: the fewest principal components that explain `threshold` of the variance."""
    centred = x - x.mean(axis=0)
    variance = np.linalg.svd(centred, compute_uv=False) ** 2
    cumulative = np.cumsum(variance) / variance.sum()
    return int(np.searchsorted(cumulative, threshold - 1e-12) + 1)


def lora_parameters(rows: int, cols: int, rank: int) -> tuple[int, int, float]:
    """Exercise 2: (full parameters, LoRA parameters, LoRA as a fraction of full)."""
    full, lora = rows * cols, rank * (rows + cols)
    return full, lora, lora / full


def compression_ratio(shape: tuple[int, int], k: int) -> float:
    """Exercise 3: numbers stored for a rank-k SVD divided by numbers in the full matrix."""
    rows, cols = shape
    return k * (rows + cols + 1) / (rows * cols)


def effective_rank(matrix: np.ndarray, tolerance: float = 0.01) -> int:
    """Exercise 4: how many singular values are at least `tolerance` times the largest."""
    s = np.linalg.svd(matrix, compute_uv=False)
    return int((s >= tolerance * s[0]).sum())
