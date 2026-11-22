import pytest

from eval_harness import careful_system, make_cases, run_eval
from eval_harness_solutions import (bootstrap_interval, cases_for_margin, corrected_accuracy, detection_rate,
                                    worst_slice)


def test_cases_for_margin():
    assert cases_for_margin(0.5, 0.05) == 385
    assert cases_for_margin(0.8, 0.01) == 6147
    assert cases_for_margin(0.8, 0.025) == pytest.approx(cases_for_margin(0.8, 0.05) * 4, abs=2)   # half the margin, 4x the cases


def test_detection_rate_grows_with_cases_and_is_low_for_no_difference():
    small = detection_rate(0.8, 0.83, 200, trials=200)
    large = detection_rate(0.8, 0.83, 2000, trials=200)
    assert small < 0.5 < large
    assert detection_rate(0.8, 0.8, 500, trials=200) < 0.06


def test_bootstrap_interval_brackets_the_mean():
    values = [1.0] * 70 + [0.0] * 30
    low, high = bootstrap_interval(values)
    assert low < 0.7 < high and high - low == pytest.approx(0.18, abs=0.04)


def test_corrected_accuracy():
    assert corrected_accuracy(0.6, 1.0, 1.0) == pytest.approx(0.6)                  # a perfect judge needs no correction
    true = 0.7
    observed = true * 0.9 + (1 - true) * (1 - 0.8)                                    # what a flawed judge reports
    assert corrected_accuracy(observed, 0.9, 0.8) == pytest.approx(true)


def test_worst_slice():
    assert worst_slice(run_eval("c", careful_system, make_cases(120)))[0] == "where"
