import math

import numpy as np
import pytest

from information_theory import (bits_per_token, cross_entropy, cross_entropy_loss, entropy,
                                kl_divergence, mutual_information, negative_log_likelihood,
                                perplexity, surprise)


def test_surprise():
    assert surprise(1.0) == 0          # a certain event tells you nothing
    assert surprise(0.5) == 1          # a coin flip: one bit
    assert surprise(1 / 8) == 3
    assert surprise(0.001) > surprise(0.1)


def test_entropy():
    assert entropy([0.5, 0.5]) == 1.0
    assert entropy([1.0, 0.0]) == 0.0
    assert entropy([0.25] * 4) == 2.0
    assert entropy([0.9, 0.1]) == pytest.approx(0.469, abs=1e-3)
    assert entropy([0.7, 0.2, 0.1]) < entropy([1 / 3] * 3) == pytest.approx(math.log2(3))


TRUE = np.array([0.5, 0.25, 0.25])


def test_cross_entropy_is_smallest_when_the_prediction_is_right():
    assert cross_entropy(TRUE, TRUE) == pytest.approx(entropy(TRUE)) == 1.5
    uniform = np.array([1 / 3] * 3)
    wrong = np.array([0.1, 0.1, 0.8])
    assert entropy(TRUE) < cross_entropy(TRUE, uniform) < cross_entropy(TRUE, wrong)
    assert cross_entropy(TRUE, uniform) == pytest.approx(math.log2(3))
    assert cross_entropy(TRUE, np.array([1.0, 0.0, 0.0])) == float("inf")


def test_kl_divergence():
    uniform = np.array([1 / 3] * 3)
    assert kl_divergence(TRUE, TRUE) == pytest.approx(0)
    assert kl_divergence(TRUE, uniform) == pytest.approx(math.log2(3) - 1.5)
    assert kl_divergence(TRUE, uniform) != pytest.approx(kl_divergence(uniform, TRUE))   # not symmetric
    rng = np.random.default_rng(0)
    for _ in range(50):
        p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
        assert kl_divergence(p, q) >= 0


def test_cross_entropy_loss():
    predicted = np.array([0.7, 0.2, 0.1])
    assert cross_entropy_loss(predicted, 0) == pytest.approx(0.357, abs=1e-3)
    assert cross_entropy_loss(predicted, 2) == pytest.approx(2.303, abs=1e-3)
    assert cross_entropy_loss(np.array([1.0, 0.0]), 0) == 0
    # It is the general formula with a one-hot target, converted from bits to nats.
    one_hot = np.array([1.0, 0.0, 0.0])
    assert cross_entropy_loss(predicted, 0) == pytest.approx(cross_entropy(one_hot, predicted) * math.log(2))


def test_perplexity():
    assert perplexity(np.full(20, 1 / 50)) == pytest.approx(50)     # uniform over 50 choices
    assert perplexity(np.ones(10)) == pytest.approx(1)              # always certain and right
    probabilities = np.array([0.5, 0.25, 0.125, 0.125])
    assert bits_per_token(probabilities) == 2.25
    assert perplexity(probabilities) == pytest.approx(2 ** 2.25)
    assert negative_log_likelihood(probabilities) == pytest.approx(2.25 * math.log(2))


def test_a_better_model_has_lower_perplexity():
    good = np.array([0.6, 0.5, 0.7, 0.4])
    bad = np.array([0.1, 0.2, 0.05, 0.1])
    assert perplexity(good) < perplexity(bad)


def test_mutual_information():
    independent = np.outer([0.3, 0.7], [0.5, 0.5])
    assert mutual_information(independent) == pytest.approx(0)
    identical = np.array([[0.5, 0.0], [0.0, 0.5]])      # knowing X tells you Y exactly
    assert mutual_information(identical) == pytest.approx(1.0)
    weather_and_bus = np.array([[0.20, 0.10], [0.10, 0.60]])
    assert 0 < mutual_information(weather_and_bus) < 1
