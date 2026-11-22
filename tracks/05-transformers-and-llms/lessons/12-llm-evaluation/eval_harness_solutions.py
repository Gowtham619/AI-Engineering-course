"""Solutions for lesson 5.12.

    uv run python tracks/05-transformers-and-llms/lessons/12-llm-evaluation/eval_harness_solutions.py
"""
from __future__ import annotations

import math
import random

from eval_harness import (careful_system, chatty_system, make_cases, mcnemar_p_value, run_eval, weak_system)


# 1. How many cases do I need? -------------------------------------------------------------------------------

def cases_for_margin(p: float, margin: float, z: float = 1.96) -> int:
    """Cases needed for a 95% interval of ± margin around an accuracy near p."""
    return math.ceil(z * z * p * (1 - p) / margin ** 2)


# 2. Power: how often would we detect a real difference? ---------------------------------------------------------

def detection_rate(p_a: float, p_b: float, n: int, correlation: float = 0.9, trials: int = 500, seed: int = 0) -> float:
    """Share of simulated evaluations of n shared cases in which McNemar finds b better than a at p < 0.05.
    `correlation` is the chance that b's outcome on a case follows the same difficulty as a's."""
    rng = random.Random(seed)
    found = 0
    for _ in range(trials):
        difficulty = [rng.random() for _ in range(n)]
        a = [d < p_a for d in difficulty]
        b = [d < p_b if rng.random() < correlation else rng.random() < p_b for d in difficulty]
        found += sum(b) > sum(a) and mcnemar_p_value(a, b) < 0.05
    return found / trials


# 3. A bootstrap interval for any metric -----------------------------------------------------------------------------

def bootstrap_interval(values: list[float], n_resamples: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n_resamples))
    return means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1]


# 4. Correct a judge's score for the judge's own errors -----------------------------------------------------------------

def corrected_accuracy(judged_rate: float, sensitivity: float, specificity: float) -> float:
    """The true accuracy implied by a judge's pass rate, given how often the judge passes correct
    answers (sensitivity) and fails incorrect ones (specificity), measured on a labelled sample."""
    return min(1.0, max(0.0, (judged_rate + specificity - 1) / (sensitivity + specificity - 1)))


# 5. Find the weakest slice ---------------------------------------------------------------------------------------------

def worst_slice(report, metric: str = "exact") -> tuple[str, float]:
    tags = sorted({t for ts in report.tags.values() for t in ts})
    return min(((t, report.mean(metric, t)) for t in tags), key=lambda pair: pair[1])


if __name__ == "__main__":
    for margin in (0.05, 0.03, 0.01):
        print(f"accuracy near 80%, ±{margin:.0%}: {cases_for_margin(0.8, margin):,} cases")

    print("\nchance of detecting 80% vs 83% (paired, McNemar, p < 0.05):")
    for n in (200, 500, 1000, 2000):
        print(f"  {n:>5} cases: {detection_rate(0.80, 0.83, n):.0%}")

    cases = make_cases()
    chatty = run_eval("chatty", chatty_system, cases)
    f1 = list(chatty.scores["f1"].values())
    low, high = bootstrap_interval(f1)
    print(f"\nchatty F1 {sum(f1) / len(f1):.3f}, bootstrap 95% interval {low:.3f} to {high:.3f}")

    print(f"\na judge passing 70% of answers, with sensitivity 0.92 and specificity 0.85, implies true accuracy "
          f"{corrected_accuracy(0.70, 0.92, 0.85):.1%}")

    for name, system in (("careful", careful_system), ("weak", weak_system)):
        tag, score = worst_slice(run_eval(name, system, cases))
        print(f"{name}: weakest slice '{tag}' at {score:.0%}")
