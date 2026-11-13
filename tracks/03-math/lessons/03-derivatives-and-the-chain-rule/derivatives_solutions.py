"""Solutions to the coding exercises for lesson 3.3."""
from __future__ import annotations

import numpy as np


def mse_gradient(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Exercise 2: gradient of mean((p - t)^2) with respect to the predictions."""
    return 2 * (predictions - targets) / predictions.size


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def softmax_jacobian(z: np.ndarray) -> np.ndarray:
    """Exercise 3: d softmax_i / d z_j = s_i (1 if i == j else 0) - s_i s_j."""
    s = softmax(z)
    return np.diag(s) - np.outer(s, s)


def linear_regression_gradient(w: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exercise 4: gradient of mean((x @ w - y)^2) with respect to w.

    Chain rule: the loss depends on the residual, the residual depends on w
    through x. Result: (2 / n) * x.T @ (x @ w - y).
    """
    return 2 * x.T @ (x @ w - y) / len(y)


def directional_derivative(grad: np.ndarray, direction: np.ndarray) -> float:
    """Exercise 5: the slope when moving in `direction`: the gradient dotted with
    the unit vector along it."""
    return float(grad @ (direction / np.linalg.norm(direction)))
