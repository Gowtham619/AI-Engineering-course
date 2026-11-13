import numpy as np
import pytest

from eval_statistics import (bootstrap_ci, mcnemar_p_value, paired_bootstrap, proportion_ci,
                             sample_size_for_margin, standard_error)


def test_standard_error_shrinks_with_the_square_root_of_n():
    rng = np.random.default_rng(0)
    small, large = rng.normal(5, 2, 100), rng.normal(5, 2, 10_000)
    assert standard_error(small) == pytest.approx(2 / 10, rel=0.2)
    assert standard_error(large) == pytest.approx(2 / 100, rel=0.05)   # 100x the data, 10x the precision


def test_proportion_ci_for_80_percent_accuracy():
    low, high = proportion_ci(80, 100)
    assert (low, high) == pytest.approx((0.711, 0.867), abs=1e-3)
    widths = [np.subtract(*proportion_ci(round(0.8 * n), n)[::-1]) for n in (50, 200, 1000, 5000)]
    assert widths == sorted(widths, reverse=True)
    assert widths[0] > 0.2 and widths[-1] < 0.025


def test_proportion_ci_behaves_at_the_extremes():
    low, high = proportion_ci(20, 20)
    assert high == 1.0 and low == pytest.approx(0.839, abs=1e-3)   # 20 out of 20 is not proof of 100%
    assert proportion_ci(0, 20)[0] == 0.0
    with pytest.raises(ValueError):
        proportion_ci(0, 0)


def test_interval_contains_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(1)
    true_accuracy, n = 0.8, 200
    covered = 0
    for _ in range(2000):
        successes = rng.binomial(n, true_accuracy)
        low, high = proportion_ci(successes, n)
        covered += low <= true_accuracy <= high
    assert covered / 2000 == pytest.approx(0.95, abs=0.02)


def test_bootstrap_ci_for_the_mean_agrees_with_the_formula():
    rng = np.random.default_rng(2)
    values = rng.normal(5, 2, 400)
    low, high = bootstrap_ci(values)
    assert low == pytest.approx(values.mean() - 1.96 * standard_error(values), abs=0.03)
    assert high == pytest.approx(values.mean() + 1.96 * standard_error(values), abs=0.03)


def test_bootstrap_works_for_statistics_without_a_formula():
    rng = np.random.default_rng(3)
    latencies = rng.exponential(scale=200, size=500)          # skewed, like real latencies
    low, high = bootstrap_ci(latencies, statistic=lambda v: np.quantile(v, 0.95))
    assert low < np.quantile(latencies, 0.95) < high


def scores(n, a_only, b_only, both):
    """Per-example correctness for two systems: `both` right, then each alone, then neither."""
    a = np.array([1] * both + [1] * a_only + [0] * b_only + [0] * (n - both - a_only - b_only))
    b = np.array([1] * both + [0] * a_only + [1] * b_only + [0] * (n - both - a_only - b_only))
    return a, b


def test_a_clear_improvement_is_detected():
    a, b = scores(200, a_only=2, b_only=14, both=138)     # 70% -> 76%
    result = paired_bootstrap(a, b)
    assert result["difference"] == pytest.approx(0.06)
    assert result["ci_low"] > 0 and result["b_wins"] > 0.99
    assert mcnemar_p_value(a, b) == pytest.approx(0.00418, abs=1e-5)


def test_a_small_difference_on_few_disagreements_is_not_evidence():
    a, b = scores(200, a_only=6, b_only=8, both=134)      # 70% -> 71%
    result = paired_bootstrap(a, b)
    assert result["difference"] == pytest.approx(0.01)
    assert result["ci_low"] < 0 < result["ci_high"]       # zero is plausible
    assert mcnemar_p_value(a, b) == pytest.approx(0.79, abs=0.01)


def test_pairing_is_more_sensitive_than_comparing_two_separate_intervals():
    a, b = scores(200, a_only=2, b_only=14, both=138)
    a_low, a_high = proportion_ci(int(a.sum()), 200)
    b_low, b_high = proportion_ci(int(b.sum()), 200)
    assert b_low < a_high                                  # the separate intervals overlap...
    assert paired_bootstrap(a, b)["ci_low"] > 0            # ...yet the paired test is decisive


def test_mcnemar_edge_cases():
    assert mcnemar_p_value([1, 0, 1], [1, 0, 1]) == 1.0    # never disagree: nothing to test
    assert mcnemar_p_value([1] * 10 + [0] * 2, [0] * 10 + [1] * 2) == pytest.approx(0.0386, abs=1e-4)
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])


def test_sample_size_for_margin():
    assert sample_size_for_margin(0.05) == 385
    assert sample_size_for_margin(0.02) == 2401
    assert sample_size_for_margin(0.01) == 9604             # halving the margin needs 4x the data
    assert sample_size_for_margin(0.02, p=0.9) == 865       # easier when accuracy is far from 50%
