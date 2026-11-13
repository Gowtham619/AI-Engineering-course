"""Lesson 3.1: vectors, matrices and the operations a neural network is made of."""
from __future__ import annotations

import math

import numpy as np

# --- Vectors --------------------------------------------------------------------------


def dot(a: np.ndarray, b: np.ndarray) -> float:
    """Multiply matching components and add them up."""
    return float(np.sum(a * b))


def norm(a: np.ndarray) -> float:
    """Length of a vector (the L2 norm): the square root of its dot product with itself."""
    return math.sqrt(dot(a, a))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of the angle between two vectors: 1 same direction, 0 perpendicular, -1 opposite."""
    return dot(a, b) / (norm(a) * norm(b))


def angle_degrees(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine_similarity(a, b)))))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return norm(a - b)


def project(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The part of a that points along b: its "shadow" on b."""
    return (dot(a, b) / dot(b, b)) * b


# --- Matrices -------------------------------------------------------------------------

def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiplication written out. Entry (i, j) is the dot product of
    row i of a with column j of b, so a's columns must equal b's rows."""
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply shapes {a.shape} and {b.shape}")
    result = np.zeros((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            result[i, j] = dot(a[i, :], b[:, j])
    return result


def rotation(degrees: float) -> np.ndarray:
    """The 2x2 matrix that rotates vectors counter-clockwise."""
    t = math.radians(degrees)
    return np.array([[math.cos(t), -math.sin(t)],
                     [math.sin(t), math.cos(t)]])


def scaling(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0.0], [0.0, sy]])


def linear_layer(x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """One layer of a neural network, before the activation: y = xW + b.

    x: (batch, inputs). weights: (inputs, outputs). bias: (outputs,).
    Returns (batch, outputs). The bias broadcasts across the batch.
    """
    return x @ weights + bias


def embedding_lookup(table: np.ndarray, token_ids: list[int]) -> np.ndarray:
    """An embedding layer is a matrix with one row per token; looking up a
    token is selecting its row. table: (vocabulary, dim) -> (len(token_ids), dim)."""
    return table[token_ids]
