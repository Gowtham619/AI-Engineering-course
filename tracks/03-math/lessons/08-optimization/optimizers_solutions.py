"""Solutions to the coding exercises for lesson 3.8."""
from __future__ import annotations

import numpy as np

from optimizers import Adam


class RMSProp:
    """Exercise 1: divide each gradient by a running average of its recent size.

    This is Adam without the momentum term and without bias correction.
    """

    def __init__(self, learning_rate: float = 0.01, beta: float = 0.9, epsilon: float = 1e-8) -> None:
        self.learning_rate, self.beta, self.epsilon = learning_rate, beta, epsilon
        self.v: np.ndarray | None = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(x)
        self.v = self.beta * self.v + (1 - self.beta) * grad ** 2
        return x - self.learning_rate * grad / (np.sqrt(self.v) + self.epsilon)


class AdamW(Adam):
    """Exercise 2: Adam with decoupled weight decay.

    The decay shrinks the weights directly, outside the adaptive update, so it
    is not rescaled by the gradient statistics.
    """

    def __init__(self, learning_rate: float = 0.001, weight_decay: float = 0.01, **kwargs) -> None:
        super().__init__(learning_rate, **kwargs)
        self.weight_decay = weight_decay

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        return super().step(x, grad) - self.learning_rate * self.weight_decay * x


def clip_by_norm(grad: np.ndarray, max_norm: float) -> np.ndarray:
    """Exercise 3: if the gradient is longer than max_norm, scale it down to
    that length. Its direction is unchanged."""
    norm = float(np.linalg.norm(grad))
    return grad if norm <= max_norm else grad * (max_norm / norm)


def sgd_linear_regression(x: np.ndarray, y: np.ndarray, learning_rate: float, epochs: int,
                          batch_size: int, seed: int = 0) -> np.ndarray:
    """Exercise 4: mini-batch stochastic gradient descent for least squares."""
    rng = np.random.default_rng(seed)
    w = np.zeros(x.shape[1])
    for _ in range(epochs):
        order = rng.permutation(len(y))               # a fresh shuffle every epoch
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            residual = x[batch] @ w - y[batch]
            w -= learning_rate * 2 * x[batch].T @ residual / len(batch)
    return w
