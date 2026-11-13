"""Lesson 3.8: gradient descent, momentum, Adam and learning-rate schedules.

    uv run python tracks/03-math/lessons/08-optimization/optimizers.py
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

Gradient = Callable[[np.ndarray], np.ndarray]


class GradientDescent:
    """Step against the gradient: x <- x - lr * g."""

    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        return x - self.learning_rate * grad


class Momentum:
    """Keep a running velocity, like a ball rolling downhill.

    Gradients that keep pointing the same way build up speed; gradients that
    flip sign from step to step cancel out.
    """

    def __init__(self, learning_rate: float, beta: float = 0.9) -> None:
        self.learning_rate, self.beta = learning_rate, beta
        self.velocity: np.ndarray | None = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.velocity is None:
            self.velocity = np.zeros_like(x)
        self.velocity = self.beta * self.velocity + grad
        return x - self.learning_rate * self.velocity


class Adam:
    """Momentum plus a separate step size for every parameter.

    m tracks the average gradient (direction). v tracks the average squared
    gradient (typical size). Dividing m by sqrt(v) gives every parameter a
    step of roughly the learning rate, however large or small its gradients are.
    """

    def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9, beta2: float = 0.999,
                 epsilon: float = 1e-8) -> None:
        self.learning_rate, self.beta1, self.beta2, self.epsilon = learning_rate, beta1, beta2, epsilon
        self.m: np.ndarray | None = None
        self.v: np.ndarray | None = None
        self.t = 0

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m, self.v = np.zeros_like(x), np.zeros_like(x)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2
        # Both averages start at zero and so are biased low at first; correct for it.
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return x - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


def minimize(grad_fn: Gradient, start: np.ndarray, optimizer, steps: int) -> np.ndarray:
    """Run the optimizer and return every point visited: shape (steps + 1, dim)."""
    x = np.asarray(start, dtype=float)
    path = [x]
    for _ in range(steps):
        x = optimizer.step(x, grad_fn(x))
        path.append(x)
    return np.array(path)


# --- Test functions ---------------------------------------------------------------------

def bowl(x: np.ndarray, steepness: float = 25.0) -> float:
    """A stretched bowl: gentle along x[0], steep along x[1]. Minimum at the origin."""
    return float(0.5 * (x[0] ** 2 + steepness * x[1] ** 2))


def bowl_gradient(x: np.ndarray, steepness: float = 25.0) -> np.ndarray:
    return np.array([x[0], steepness * x[1]])


def rosenbrock(x: np.ndarray) -> float:
    """A curved, narrow valley. Minimum at (1, 1). A classic hard case."""
    return float((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2)


def rosenbrock_gradient(x: np.ndarray) -> np.ndarray:
    return np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2),
                     200 * (x[1] - x[0] ** 2)])


# --- Learning-rate schedules --------------------------------------------------------------

def warmup_cosine(step: int, total_steps: int, peak: float, warmup_steps: int,
                  floor: float = 0.0) -> float:
    """Rise linearly to the peak, then follow half a cosine wave down to the floor.

    The standard schedule for training transformers.
    """
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * min(1.0, progress)))


if __name__ == "__main__":
    start = np.array([10.0, 1.0])
    print("stretched bowl, 100 steps from (10, 1); the minimum is 0 at (0, 0)")
    for name, optimizer in [("gradient descent lr=0.07", GradientDescent(0.07)),
                            ("gradient descent lr=0.09", GradientDescent(0.09)),
                            ("momentum         lr=0.02", Momentum(0.02)),
                            ("adam             lr=0.5 ", Adam(0.5))]:
        path = minimize(bowl_gradient, start, optimizer, 100)
        print(f"  {name}:  f = {bowl(path[-1]):.2e}")
