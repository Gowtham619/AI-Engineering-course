"""Solutions to the coding exercises for lesson 3.1."""
from __future__ import annotations

import numpy as np


def output_shape(a_shape: tuple[int, int], b_shape: tuple[int, int]) -> tuple[int, int] | None:
    """Exercise 1: the shape of a @ b, or None if they cannot be multiplied."""
    return (a_shape[0], b_shape[1]) if a_shape[1] == b_shape[0] else None


def most_similar(query: np.ndarray, vectors: np.ndarray, k: int) -> list[int]:
    """Exercise 2: indices of the k rows most similar to query by cosine, best first."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = unit @ (query / np.linalg.norm(query))
    return np.argsort(-scores)[:k].tolist()


def analogy(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exercise 3: the vector that is to c what b is to a."""
    return c + (b - a)


def parameter_count(layer_sizes: list[int]) -> int:
    """Exercise 4: weights plus biases in a fully connected network.

    A layer from m inputs to n outputs has an (m, n) weight matrix and n biases.
    """
    return sum(m * n + n for m, n in zip(layer_sizes, layer_sizes[1:]))


def remove_direction(vectors: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Exercise 5: subtract from every row its projection onto `direction`."""
    unit = direction / np.linalg.norm(direction)
    return vectors - np.outer(vectors @ unit, unit)
