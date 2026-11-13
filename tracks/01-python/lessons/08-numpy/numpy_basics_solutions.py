"""Solutions to the coding exercises for lesson 1.8."""
from __future__ import annotations

import numpy as np


def pairwise_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exercise 1: Euclidean distance between every row of a and every row of b.

    a[:, None, :] has shape (n, 1, d) and b[None, :, :] has shape (1, m, d).
    Subtracting broadcasts to (n, m, d): every pair's difference, with no loop.
    """
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Exercise 2: labels [2, 0] with 3 classes -> [[0, 0, 1], [1, 0, 0]]."""
    result = np.zeros((len(labels), num_classes))
    result[np.arange(len(labels)), labels] = 1.0  # one (row, column) pair per label
    return result


def standardize(x: np.ndarray) -> np.ndarray:
    """Exercise 3: give every column mean 0 and standard deviation 1.

    Constant columns have a standard deviation of 0; they become all zeros.
    """
    std = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(std == 0, 1.0, std)


def mean_pool(token_embeddings: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Exercise 4: average each sequence's token vectors, ignoring padding.

    token_embeddings: (batch, tokens, d). mask: (batch, tokens), 1 for real
    tokens and 0 for padding. Returns (batch, d).
    """
    weights = mask[:, :, None]                       # (batch, tokens, 1)
    summed = (token_embeddings * weights).sum(axis=1)
    counts = np.maximum(weights.sum(axis=1), 1)      # avoid dividing by zero
    return summed / counts
