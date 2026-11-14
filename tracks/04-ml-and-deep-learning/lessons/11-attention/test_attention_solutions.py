import numpy as np
import pytest

pytest.importorskip("torch")               # attention.py defines its PyTorch classes at import time

from attention import self_attention  # noqa: E402
from attention_solutions import (attention_cost, attention_entropy, combined_mask,  # noqa: E402
                                 cross_attention, padding_mask, sinusoidal_positions)


def test_padding_mask():
    assert padding_mask([3, 1], 4).astype(int).tolist() == [[1, 1, 1, 0], [1, 0, 0, 0]]


def test_combined_mask_hides_both_the_future_and_the_padding():
    mask = combined_mask(length=4, real_length=3)
    assert mask.astype(int).tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 0]]
    x = np.random.default_rng(0).normal(size=(4, 6))
    _, weights = self_attention(x, mask)
    assert np.allclose(weights[:, 3], 0)                    # nobody attends to the padding position


def test_sinusoidal_positions():
    encoding = sinusoidal_positions(50, 16)
    assert encoding.shape == (50, 16) and np.abs(encoding).max() <= 1
    assert np.allclose(encoding[0, 0::2], 0) and np.allclose(encoding[0, 1::2], 1)   # sin(0), cos(0)
    assert len({tuple(row.round(6)) for row in encoding}) == 50                       # every position is distinct
    # Nearby positions have more similar encodings than distant ones.
    similarity = lambda a, b: float(encoding[a] @ encoding[b])
    assert similarity(10, 11) > similarity(10, 20) > similarity(10, 40)


def test_cross_attention_shapes():
    rng = np.random.default_rng(1)
    output, weights = cross_attention(rng.normal(size=(3, 8)), rng.normal(size=(7, 8)))
    assert output.shape == (3, 8) and weights.shape == (3, 7)


def test_attention_cost_is_quadratic_in_length():
    short, long = attention_cost(1_000, 512), attention_cost(2_000, 512)
    assert long["score_entries"] == 4 * short["score_entries"]
    assert attention_cost(100_000, 1)["score_entries"] == 10_000_000_000


def test_attention_entropy():
    weights = np.array([[1.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25], [0.5, 0.5, 0.0, 0.0]])
    assert attention_entropy(weights) == pytest.approx([0.0, 2.0, 1.0])
