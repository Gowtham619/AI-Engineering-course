import numpy as np
import pytest

from sampling import (gaussian_pdf, greedy, sample_categorical, sample_means, sample_next_token,
                      softmax, top_k_filter, top_p_filter)

LOGITS = np.array([3.0, 2.5, 1.0, 0.5, -2.0])


def test_gaussian_pdf():
    assert gaussian_pdf(0) == pytest.approx(0.3989, abs=1e-4)
    assert gaussian_pdf(1) == gaussian_pdf(-1) < gaussian_pdf(0)       # symmetric, peaked at the mean
    assert gaussian_pdf(10, mean=10, std=2) == pytest.approx(0.1995, abs=1e-4)
    xs = np.linspace(-8, 8, 16_001)
    area = sum(gaussian_pdf(x) for x in xs) * (xs[1] - xs[0])
    assert area == pytest.approx(1.0, abs=1e-6)                         # total probability is 1


def test_softmax_is_a_distribution_that_keeps_the_ranking():
    p = softmax(LOGITS)
    assert p.sum() == pytest.approx(1.0) and (p > 0).all()
    assert list(np.argsort(-p)) == list(np.argsort(-LOGITS))
    assert np.allclose(softmax(LOGITS + 100), p)     # only differences between logits matter


def test_temperature_sharpens_or_flattens():
    cold, normal, hot = softmax(LOGITS, 0.2), softmax(LOGITS, 1.0), softmax(LOGITS, 5.0)
    assert cold[0] > normal[0] > hot[0]
    assert cold[0] > 0.9                                       # almost greedy
    assert np.allclose(softmax(LOGITS, 1e6), 0.2, atol=1e-4)   # almost uniform over 5 tokens
    with pytest.raises(ValueError):
        softmax(LOGITS, 0)


def test_sample_categorical_matches_the_probabilities():
    rng = np.random.default_rng(0)
    probabilities = np.array([0.5, 0.3, 0.2])
    draws = [sample_categorical(probabilities, rng) for _ in range(20_000)]
    frequencies = np.bincount(draws, minlength=3) / len(draws)
    assert np.allclose(frequencies, probabilities, atol=0.015)
    assert sample_categorical(np.array([0.0, 1.0, 0.0]), rng) == 1


def test_top_k_filter():
    p = softmax(LOGITS)
    kept = top_k_filter(p, 2)
    assert (kept > 0).sum() == 2 and kept.sum() == pytest.approx(1.0)
    assert kept[0] / kept[1] == pytest.approx(p[0] / p[1])     # relative odds are unchanged
    assert np.array_equal(top_k_filter(p, 10), p)


def test_top_p_filter_keeps_the_smallest_set_reaching_p():
    p = np.array([0.5, 0.3, 0.15, 0.05])
    assert (top_p_filter(p, 0.5) > 0).sum() == 1
    assert (top_p_filter(p, 0.6) > 0).sum() == 2     # 0.5 is not enough; adding 0.3 crosses 0.6
    assert (top_p_filter(p, 0.8) > 0).sum() == 2
    assert (top_p_filter(p, 0.9) > 0).sum() == 3
    assert np.allclose(top_p_filter(p, 0.8), [0.625, 0.375, 0, 0])


def test_top_p_adapts_to_confidence_while_top_k_does_not():
    confident = np.array([0.97, 0.01, 0.01, 0.01])
    uncertain = np.array([0.25, 0.25, 0.25, 0.25])
    assert (top_p_filter(confident, 0.9) > 0).sum() == 1
    assert (top_p_filter(uncertain, 0.9) > 0).sum() == 4
    assert (top_k_filter(confident, 2) > 0).sum() == 2


def test_sample_next_token():
    rng = np.random.default_rng(1)
    assert sample_next_token(LOGITS, rng, temperature=0) == greedy(LOGITS) == 0
    draws = [sample_next_token(LOGITS, rng, top_k=2) for _ in range(500)]
    assert set(draws) == {0, 1}                                   # only the top two ever appear
    varied = {sample_next_token(LOGITS, rng, temperature=2.0) for _ in range(500)}
    assert len(varied) >= 4                                       # high temperature explores


def test_same_seed_gives_the_same_tokens():
    a = [sample_next_token(LOGITS, np.random.default_rng(7)) for _ in range(3)]
    b = [sample_next_token(LOGITS, np.random.default_rng(7)) for _ in range(3)]
    assert a == b


def test_central_limit_theorem():
    rng = np.random.default_rng(2)
    skewed = lambda r, n: r.exponential(scale=1.0, size=n)    # mean 1, std 1, very lopsided
    means = sample_means(skewed, sample_size=100, n_samples=4000, rng=rng)
    assert means.mean() == pytest.approx(1.0, abs=0.01)
    assert means.std() == pytest.approx(1 / np.sqrt(100), abs=0.01)   # std / sqrt(n)
    within_two = np.mean(np.abs(means - 1.0) < 2 * 0.1)
    assert within_two == pytest.approx(0.954, abs=0.02)               # as for a bell curve
