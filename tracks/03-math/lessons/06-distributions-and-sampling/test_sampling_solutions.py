import numpy as np
import pytest

from sampling import softmax
from sampling_solutions import (apply_repetition_penalty, entropy_bits, generate,
                                gumbel_max_sample, temperature_for_top_probability)

LOGITS = np.array([3.0, 2.5, 1.0, 0.5, -2.0])


def test_entropy_bits():
    assert entropy_bits(np.array([0.5, 0.5])) == 1.0
    assert entropy_bits(np.full(8, 1 / 8)) == 3.0
    assert entropy_bits(np.array([1.0, 0.0])) == 0.0
    entropies = [entropy_bits(softmax(LOGITS, t)) for t in (0.2, 1.0, 5.0)]
    assert entropies == sorted(entropies)             # hotter means more uncertain


def test_temperature_for_top_probability():
    temperature = temperature_for_top_probability(LOGITS, 0.8)
    assert softmax(LOGITS, temperature).max() == pytest.approx(0.8, abs=1e-6)
    assert temperature < 1 < temperature_for_top_probability(LOGITS, 0.3)


def test_repetition_penalty_lowers_seen_tokens_only():
    adjusted = apply_repetition_penalty(LOGITS, [0, 4, 0], penalty=1.5)
    assert adjusted[0] == 2.0 and adjusted[4] == -3.0          # both moved down
    assert adjusted[1:4].tolist() == LOGITS[1:4].tolist()
    assert softmax(adjusted)[0] < softmax(LOGITS)[0]
    assert LOGITS[0] == 3.0                                    # the input is not modified


def test_gumbel_max_matches_softmax():
    rng = np.random.default_rng(0)
    draws = [gumbel_max_sample(LOGITS, rng) for _ in range(30_000)]
    frequencies = np.bincount(draws, minlength=5) / len(draws)
    assert np.allclose(frequencies, softmax(LOGITS), atol=0.012)


def test_generate():
    # A fake model that strongly prefers the token after the last one it produced.
    def logits_for(tokens):
        scores = np.zeros(5)
        scores[(tokens[-1] + 1) % 5 if tokens else 0] = 10.0
        return scores

    assert generate(logits_for, 7, seed=0, temperature=0) == [0, 1, 2, 3, 4, 0, 1]
    assert generate(logits_for, 20, seed=3, temperature=1.0) == generate(
        logits_for, 20, seed=3, temperature=1.0)                       # reproducible
    hot = generate(logits_for, 200, seed=1, temperature=50.0)
    assert hot != generate(logits_for, 200, seed=1, temperature=0)     # randomness changes the output
