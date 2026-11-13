"""Solutions to the coding exercises for lesson 4.4."""
from __future__ import annotations

import numpy as np

from bias_variance import fit, mse, predict


def diagnose(train_error: float, val_error: float, target_error: float) -> str:
    """Exercise 1: name the problem from the two errors and the error you need."""
    if val_error <= target_error:
        return "good fit"              # it meets the requirement; the gap does not matter
    if train_error > 1.5 * target_error:
        return "underfitting"          # cannot even fit the data it has seen
    if val_error > 1.5 * train_error:
        return "overfitting"           # fits what it has seen, fails on what it has not
    return "good fit"


def select_l2(x: np.ndarray, y: np.ndarray, degree: int, candidates: list[float], k: int = 5,
              seed: int = 0) -> float:
    """Exercise 2: choose the penalty by k-fold cross-validation."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(y)), k)

    def cv_error(l2: float) -> float:
        errors = []
        for i in range(k):
            train = np.concatenate(folds[:i] + folds[i + 1:])
            coefficients = fit(x[train], y[train], degree, l2)
            errors.append(mse(y[folds[i]], predict(coefficients, x[folds[i]])))
        return float(np.mean(errors))

    return min(candidates, key=cv_error)


def soft_threshold(w: np.ndarray, amount: float) -> np.ndarray:
    """Exercise 3: the update that an L1 penalty produces. Shrink every weight
    towards zero by `amount`, and set those that would cross zero to exactly zero."""
    return np.sign(w) * np.maximum(np.abs(w) - amount, 0.0)


def ensemble_variance(single_variance: float, n_models: int, correlation: float) -> float:
    """Exercise 4: variance of the average of n models whose errors have the
    given pairwise correlation.

        correlation * var + (1 - correlation) * var / n

    With correlation 0 the variance falls as 1/n; with correlation 1 averaging
    does nothing.
    """
    return correlation * single_variance + (1 - correlation) * single_variance / n_models


def augment_with_noise(x: np.ndarray, y: np.ndarray, copies: int, scale: float,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 5: add jittered copies of every input, keeping its label."""
    rng = np.random.default_rng(seed)
    xs = [x] + [x + rng.normal(scale=scale, size=x.shape) for _ in range(copies)]
    return np.concatenate(xs), np.tile(y, copies + 1)
