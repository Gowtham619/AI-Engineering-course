import math

import numpy as np
import pytest

from information_theory import cross_entropy_loss
from information_theory_solutions import (information_gain, js_divergence, label_smoothing_loss,
                                          perplexity_from_loss, text_entropy_bits_per_char)


def test_js_divergence_is_symmetric_and_bounded():
    p, q = np.array([0.9, 0.1]), np.array([0.2, 0.8])
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p))
    assert js_divergence(p, p) == pytest.approx(0)
    assert js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)   # finite


def test_label_smoothing_loss():
    predicted = np.array([0.7, 0.2, 0.1])
    assert label_smoothing_loss(predicted, 0, 0.0) == pytest.approx(cross_entropy_loss(predicted, 0))
    assert label_smoothing_loss(predicted, 0, 0.1) > label_smoothing_loss(predicted, 0, 0.0)
    # With smoothing, a near-certain prediction is penalized more than a merely confident one.
    overconfident = np.array([0.998, 0.001, 0.001])
    assert label_smoothing_loss(overconfident, 0, 0.1) > label_smoothing_loss(
        np.array([0.9, 0.05, 0.05]), 0, 0.1)


def test_perplexity_from_loss():
    assert perplexity_from_loss(0.0) == 1.0
    assert perplexity_from_loss(math.log(50)) == pytest.approx(50)
    assert perplexity_from_loss(3.0) == pytest.approx(20.09, abs=0.01)


def test_text_entropy():
    assert text_entropy_bits_per_char("aaaa") == 0.0
    assert text_entropy_bits_per_char("abab") == 1.0
    assert text_entropy_bits_per_char("abcdefgh") == 3.0
    english = "the quick brown fox jumps over the lazy dog and runs away"
    assert 3.5 < text_entropy_bits_per_char(english) < 4.5


def test_information_gain():
    # 10 spam and 10 ham; a perfect split separates them completely.
    assert information_gain([10, 10], [[10, 0], [0, 10]]) == pytest.approx(1.0)
    assert information_gain([10, 10], [[5, 5], [5, 5]]) == pytest.approx(0.0)    # a useless split
    assert 0 < information_gain([10, 10], [[8, 2], [2, 8]]) < 1
