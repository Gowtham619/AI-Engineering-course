import numpy as np
import pytest

from eval_statistics_solutions import (bonferroni, chance_of_false_alarm, cohens_kappa,
                                       permutation_test, seeds_summary)


def scores(n, a_only, b_only, both):
    a = np.array([1] * both + [1] * a_only + [0] * b_only + [0] * (n - both - a_only - b_only))
    b = np.array([1] * both + [0] * a_only + [1] * b_only + [0] * (n - both - a_only - b_only))
    return a, b


def test_permutation_test():
    clear = permutation_test(*scores(200, a_only=2, b_only=14, both=138))
    noise = permutation_test(*scores(200, a_only=6, b_only=8, both=134))
    assert clear < 0.01 and noise > 0.5
    assert permutation_test([1, 0, 1], [1, 0, 1]) == 1.0


def test_multiple_comparisons():
    assert chance_of_false_alarm(1) == pytest.approx(0.05)
    assert chance_of_false_alarm(20) == pytest.approx(0.642, abs=1e-3)
    assert bonferroni([0.04, 0.001, 0.02, 0.3]) == [False, True, False, False]   # threshold 0.0125


def test_cohens_kappa():
    a = ["good", "good", "bad", "bad", "good", "bad"]
    assert cohens_kappa(a, a) == 1.0
    assert cohens_kappa(a, ["bad", "bad", "good", "good", "bad", "good"]) == -1.0
    # Both raters say "good" 90% of the time and agree on 82% of items:
    # impressive-sounding, but exactly what chance would produce.
    r1 = ["good"] * 81 + ["good"] * 9 + ["bad"] * 9 + ["bad"] * 1
    r2 = ["good"] * 81 + ["bad"] * 9 + ["good"] * 9 + ["bad"] * 1
    assert np.mean(np.array(r1) == np.array(r2)) == 0.82
    assert cohens_kappa(r1, r2) == pytest.approx(0.0, abs=1e-9)


def test_seeds_summary():
    mean, std = seeds_summary([0.71, 0.74, 0.69, 0.73, 0.73])
    assert mean == pytest.approx(0.72) and std == pytest.approx(0.02)
