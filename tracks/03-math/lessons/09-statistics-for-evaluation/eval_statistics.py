"""Lesson 3.9: is one model really better than another? Statistics for evaluation.

    uv run python tracks/03-math/lessons/09-statistics-for-evaluation/eval_statistics.py
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

Z_95 = 1.959964  # 95% of a normal distribution lies within this many standard errors


def standard_error(values: Sequence[float]) -> float:
    """How much the mean of a sample this size would vary from sample to sample."""
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1) / math.sqrt(len(values)))


def proportion_ci(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson confidence interval for a proportion such as accuracy.

    Preferred over the simpler p +/- z * sqrt(p(1-p)/n), which breaks down for
    small samples and for proportions near 0 or 1.
    """
    if n == 0:
        raise ValueError("n must be positive")
    p = successes / n
    denominator = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def bootstrap_ci(values: Sequence[float], statistic: Callable[[np.ndarray], float] = np.mean,
                 n_resamples: int = 5000, confidence: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """A confidence interval for any statistic, by resampling.

    Draw many new samples of the same size from the data, with replacement,
    compute the statistic on each, and take the middle 95% of the results.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(values), size=(n_resamples, len(values)))
    results = np.array([statistic(values[row]) for row in indices])
    tail = (1 - confidence) / 2
    return float(np.quantile(results, tail)), float(np.quantile(results, 1 - tail))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000,
                     seed: int = 0) -> dict[str, float]:
    """Compare two systems scored on the *same* examples.

    Resample examples, keeping each example's pair of scores together, and
    look at the difference in means. Returns the observed difference (b - a),
    its 95% interval, and how often b came out ahead.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("paired comparison needs scores for the same examples")
    difference = b - a
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(difference), size=(n_resamples, len(difference)))
    means = difference[indices].mean(axis=1)
    return {
        "difference": float(difference.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "b_wins": float((means > 0).mean()),
    }


def mcnemar_p_value(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> float:
    """Exact McNemar test for two classifiers on the same examples.

    Only the examples where they disagree carry information. If the systems
    were equally good, each disagreement would favour either one with
    probability 1/2, so ask how unlikely a split this lopsided is.
    """
    a, b = np.asarray(a_correct, dtype=bool), np.asarray(b_correct, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def sample_size_for_margin(margin: float, p: float = 0.5, z: float = Z_95) -> int:
    """How many examples are needed to measure a proportion to within +/- margin.

    p = 0.5 is the worst case, so the default is safe when you do not know p.
    """
    return math.ceil(z ** 2 * p * (1 - p) / margin ** 2)


if __name__ == "__main__":
    for n in (50, 200, 1000, 5000):
        low, high = proportion_ci(round(0.8 * n), n)
        print(f"80% accuracy on {n:>5} examples: 95% interval {low:.3f} to {high:.3f} "
              f"(+/- {100 * (high - low) / 2:.1f} points)")
    print(f"\nexamples needed for +/- 2 points: {sample_size_for_margin(0.02):,}")
