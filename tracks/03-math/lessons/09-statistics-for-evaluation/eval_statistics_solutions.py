"""Solutions to the coding exercises for lesson 3.9."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def permutation_test(a: Sequence[float], b: Sequence[float], n_permutations: int = 10_000,
                     seed: int = 0) -> float:
    """Exercise 1: paired permutation test. Returns a two-sided p-value.

    If the two systems were interchangeable, swapping their scores on any
    example would change nothing. So flip the sign of each difference at
    random and see how often the mean difference is as large as the real one.
    """
    difference = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    observed = abs(difference.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, len(difference)))
    permuted = np.abs((signs * difference).mean(axis=1))
    return float((permuted >= observed - 1e-12).mean())


def bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Exercise 2: which results stay significant after correcting for running many tests."""
    threshold = alpha / len(p_values)
    return [p < threshold for p in p_values]


def chance_of_false_alarm(n_tests: int, alpha: float = 0.05) -> float:
    """Exercise 2: probability that at least one of n true-null tests looks significant."""
    return 1 - (1 - alpha) ** n_tests


def cohens_kappa(rater_a: Sequence[object], rater_b: Sequence[object]) -> float:
    """Exercise 3: agreement between two raters, corrected for chance.

    1 is perfect agreement, 0 is what chance alone would give.
    """
    a, b = np.asarray(rater_a), np.asarray(rater_b)
    observed = float((a == b).mean())
    expected = sum(float((a == label).mean()) * float((b == label).mean())
                   for label in np.union1d(a, b))
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def seeds_summary(scores: Sequence[float]) -> tuple[float, float]:
    """Exercise 4: mean and sample standard deviation over repeated runs."""
    values = np.asarray(scores, dtype=float)
    return float(values.mean()), float(values.std(ddof=1))
