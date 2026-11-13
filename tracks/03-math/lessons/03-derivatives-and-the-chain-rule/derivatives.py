"""Lesson 3.3: derivatives, gradients, the chain rule and gradient checking."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

Scalar = Callable[[float], float]
Field = Callable[[np.ndarray], float]


# --- Numerical derivatives: the definition, run on a computer ---------------------------

def derivative(f: Scalar, x: float, h: float = 1e-5) -> float:
    """Slope of f at x, by the central difference (f(x+h) - f(x-h)) / 2h.

    Stepping both ways cancels most of the error that a one-sided step leaves.
    """
    return (f(x + h) - f(x - h)) / (2 * h)


def gradient(f: Field, x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """The vector of partial derivatives: nudge one input at a time, hold the rest."""
    grad = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        step = np.zeros_like(x, dtype=float)
        step.flat[i] = h
        grad.flat[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad


def jacobian(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """For a function with several outputs: entry (i, j) is how output i changes with input j."""
    columns = []
    for j in range(x.size):
        step = np.zeros_like(x, dtype=float)
        step[j] = h
        columns.append((f(x + step) - f(x - step)) / (2 * h))
    return np.stack(columns, axis=1)


# --- Activation functions and their derivatives -----------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    s = sigmoid(x)
    return s * (1 - s)


def tanh_derivative(x: np.ndarray) -> np.ndarray:
    return 1 - np.tanh(x) ** 2


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


# --- The chain rule -----------------------------------------------------------------------

def chain(outer_derivative: Scalar, inner: Scalar, inner_derivative: Scalar, x: float) -> float:
    """Derivative of outer(inner(x)): the outer slope, taken at inner(x), times the inner slope."""
    return outer_derivative(inner(x)) * inner_derivative(x)


def loss_and_gradient(w: float, b: float, x: float, y: float) -> tuple[float, float, float]:
    """One neuron with a squared-error loss, differentiated step by step.

        z = w * x + b        a = sigmoid(z)        loss = (a - y) ** 2

    Work backwards from the loss, multiplying local slopes:

        dloss/da = 2 (a - y)
        da/dz    = a (1 - a)
        dz/dw    = x          dz/db = 1
    """
    z = w * x + b
    a = float(sigmoid(np.array(z)))
    loss = (a - y) ** 2
    dloss_dz = 2 * (a - y) * a * (1 - a)
    return loss, dloss_dz * x, dloss_dz


# --- Gradient checking: test a hand-derived gradient against the numerical one ----------

def gradient_check(f: Field, analytic: np.ndarray, x: np.ndarray, h: float = 1e-5) -> float:
    """Relative difference between an analytic gradient and the numerical one.

    Below about 1e-6 means the derivation is almost certainly right; above
    1e-3 means it is almost certainly wrong.
    """
    numeric = gradient(f, x, h)
    scale = np.linalg.norm(analytic) + np.linalg.norm(numeric)
    return float(np.linalg.norm(analytic - numeric) / scale) if scale else 0.0
