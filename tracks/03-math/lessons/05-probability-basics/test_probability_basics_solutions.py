import pytest

from probability_basics_solutions import (at_least_one, expected_attempts, expected_cost,
                                          monty_hall, pipeline_success, repeated_tests)


def test_monty_hall():
    assert monty_hall(switch=True, trials=50_000) == pytest.approx(2 / 3, abs=0.01)
    assert monty_hall(switch=False, trials=50_000) == pytest.approx(1 / 3, abs=0.01)


def test_repeated_tests():
    assert repeated_tests(0.01, 0.9, 0.05, positives=0) == 0.01
    assert repeated_tests(0.01, 0.9, 0.05, positives=1) == pytest.approx(0.1538, abs=1e-4)
    assert repeated_tests(0.01, 0.9, 0.05, positives=2) == pytest.approx(0.766, abs=1e-3)
    assert repeated_tests(0.01, 0.9, 0.05, positives=3) > 0.98


def test_pipeline_success_compounds():
    assert pipeline_success(0.95, 1) == 0.95
    assert pipeline_success(0.95, 10) == pytest.approx(0.599, abs=1e-3)
    assert pipeline_success(0.99, 50) == pytest.approx(0.605, abs=1e-3)


def test_expected_attempts_and_cost():
    assert expected_attempts(0.5) == 2 and expected_attempts(0.8) == pytest.approx(1.25)
    assert expected_cost(0.8, 0.01, max_attempts=1) == pytest.approx(0.01)
    assert expected_cost(0.8, 0.01, max_attempts=3) == pytest.approx(0.01 * (1 + 0.2 + 0.04))
    # With no cap, the cost approaches cost / success.
    assert expected_cost(0.8, 0.01, max_attempts=200) == pytest.approx(0.0125)


def test_at_least_one():
    assert at_least_one(0.01, 100) == pytest.approx(0.634, abs=1e-3)
    assert at_least_one(0.5, 1) == 0.5
