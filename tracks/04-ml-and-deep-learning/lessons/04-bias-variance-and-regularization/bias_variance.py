"""Lesson 4.4: underfitting, overfitting, and the tools that control them.

    uv run python tracks/04-ml-and-deep-learning/lessons/04-bias-variance-and-regularization/bias_variance.py
"""
from __future__ import annotations

import numpy as np

NOISE = 0.3


def true_function(x: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * x)


def make_data(n: int, rng: np.random.Generator, noise: float = NOISE) -> tuple[np.ndarray, np.ndarray]:
    """n points from the true curve on [-1, 1], plus noise that no model can predict."""
    x = rng.uniform(-1, 1, size=n)
    return x, true_function(x) + rng.normal(scale=noise, size=n)


def features(x: np.ndarray, degree: int) -> np.ndarray:
    """Columns 1, x, x^2, ..., x^degree. Higher degree means a more flexible model."""
    return np.polynomial.polynomial.polyvander(x, degree)


def fit(x: np.ndarray, y: np.ndarray, degree: int, l2: float = 0.0) -> np.ndarray:
    """Least-squares polynomial fit, with an optional L2 penalty on every
    coefficient except the constant."""
    design = features(x, degree)
    if l2 == 0:
        return np.linalg.lstsq(design, y, rcond=None)[0]
    penalty = l2 * np.eye(degree + 1)
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def predict(coefficients: np.ndarray, x: np.ndarray) -> np.ndarray:
    return features(x, len(coefficients) - 1) @ coefficients


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def train_and_validation_error(degree: int, l2: float = 0.0, n_train: int = 30,
                               seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x_train, y_train = make_data(n_train, rng)
    x_val, y_val = make_data(2000, rng)
    coefficients = fit(x_train, y_train, degree, l2)
    return mse(y_train, predict(coefficients, x_train)), mse(y_val, predict(coefficients, x_val))


def bias_variance(degree: int, l2: float = 0.0, n_train: int = 30, n_datasets: int = 300,
                  seed: int = 0) -> tuple[float, float]:
    """Measure bias^2 and variance by training on many different datasets.

    Bias: how far the *average* fitted curve is from the truth. It is the
    error of the model family itself, however much data you average over.
    Variance: how much the fitted curve changes from one dataset to another.
    """
    rng = np.random.default_rng(seed)
    grid = np.linspace(-1, 1, 200)
    curves = np.array([predict(fit(*make_data(n_train, rng), degree, l2), grid)
                       for _ in range(n_datasets)])
    bias_squared = float(np.mean((curves.mean(axis=0) - true_function(grid)) ** 2))
    variance = float(np.mean(curves.var(axis=0)))
    return bias_squared, variance


def typical_errors(degree: int, l2: float = 0.0, n_train: int = 30, n_datasets: int = 200,
                   seed: int = 0) -> tuple[float, float]:
    """(mean training error, median validation error) over many random datasets.

    One dataset is one roll of the dice. The median is used for validation
    error because a flexible model occasionally produces an enormous error
    that would dominate a mean.
    """
    errors = [train_and_validation_error(degree, l2, n_train, seed + i) for i in range(n_datasets)]
    return float(np.mean([e[0] for e in errors])), float(np.median([e[1] for e in errors]))


def learning_curve(degree: int, sizes: list[int], seed: int = 0) -> list[tuple[int, float, float]]:
    """(training size, typical training error, typical validation error)."""
    return [(n, *typical_errors(degree, n_train=n, n_datasets=60, seed=seed)) for n in sizes]


def early_stopping_step(validation_losses: list[float], patience: int) -> int:
    """The step with the best validation loss, found by stopping once `patience`
    steps have passed without a new best."""
    best_loss, best_step = float("inf"), 0
    for step, loss in enumerate(validation_losses):
        if loss < best_loss:
            best_loss, best_step = loss, step
        elif step - best_step >= patience:
            break
    return best_step


def dropout(x: np.ndarray, rate: float, rng: np.random.Generator, training: bool = True) -> np.ndarray:
    """Randomly zero a fraction `rate` of the values during training.

    The survivors are scaled up by 1 / (1 - rate) so the expected value is
    unchanged, which means nothing needs to change at inference time.
    """
    if not training or rate == 0:
        return x
    keep = rng.random(x.shape) >= rate
    return x * keep / (1 - rate)


if __name__ == "__main__":
    print(f"30 training points from a sine curve with noise; the noise alone costs {NOISE ** 2:.2f}\n")
    print(f"{'degree':>6} {'train error':>12} {'val error':>10} {'bias^2':>8} {'variance':>10}")
    for degree in (1, 3, 5, 9, 12):
        train, val = typical_errors(degree)
        bias_squared, variance = bias_variance(degree)
        print(f"{degree:>6} {train:>12.3f} {val:>10.3f} {bias_squared:>8.3f} {variance:>10.3f}")
    print("\ndegree 12 with an L2 penalty:")
    print(f"{'l2':>8} {'train error':>12} {'val error':>10} {'bias^2':>8} {'variance':>10}")
    for l2 in (0.0, 0.01, 1.0, 10.0):
        train, val = typical_errors(12, l2)
        bias_squared, variance = bias_variance(12, l2)
        print(f"{l2:>8g} {train:>12.3f} {val:>10.3f} {bias_squared:>8.3f} {variance:>10.3f}")
    print("\ndegree 9, more training data:")
    for n, train, val in learning_curve(9, [15, 30, 100, 1000]):
        print(f"  {n:>5} points: train {train:.3f}   val {val:.3f}")
