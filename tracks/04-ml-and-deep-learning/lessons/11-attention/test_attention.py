import numpy as np
import pytest

torch = pytest.importorskip("torch")       # attention.py defines its PyTorch classes at import time
from torch import nn  # noqa: E402

from attention import (AttentionClassifier, MultiHeadAttention, attention, causal_mask,  # noqa: E402
                       self_attention, softmax, train_remember_first)


def test_worked_example():
    keys = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    values = np.array([[10.0], [20.0], [30.0]])
    output, weights = attention(np.array([[4.0, 0.0]]), keys, values)
    # Scores 4, 0, 4, divided by sqrt(2): 2.83, 0, 2.83.
    assert np.allclose(weights[0], [0.486, 0.029, 0.486], atol=1e-3)
    assert output[0, 0] == pytest.approx(20.0)


def test_weights_are_a_distribution_and_output_is_a_weighted_average():
    rng = np.random.default_rng(0)
    q, k, v = rng.normal(size=(4, 8)), rng.normal(size=(6, 8)), rng.normal(size=(6, 3))
    output, weights = attention(q, k, v)
    assert weights.shape == (4, 6) and output.shape == (4, 3)
    assert np.allclose(weights.sum(axis=1), 1) and (weights >= 0).all()
    assert (output.min(axis=0) >= v.min(axis=0) - 1e-9).all()        # an average stays inside the values' range
    assert (output.max(axis=0) <= v.max(axis=0) + 1e-9).all()


def test_a_strong_match_becomes_a_hard_lookup():
    keys = np.eye(3) * 50.0                         # three very distinct keys
    values = np.array([[1.0], [2.0], [3.0]])
    output, weights = attention(keys[[1]], keys, values)
    assert weights[0, 1] > 0.999 and output[0, 0] == pytest.approx(2.0, abs=1e-3)


def test_identical_keys_get_equal_weight():
    keys = np.ones((5, 4))
    _, weights = attention(np.ones((1, 4)), keys, np.arange(5.0)[:, None])
    assert np.allclose(weights, 0.2)


def test_causal_mask_blocks_the_future():
    mask = causal_mask(4)
    assert mask.astype(int).tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]
    x = np.random.default_rng(1).normal(size=(4, 6))
    _, weights = self_attention(x, mask)
    assert np.allclose(np.triu(weights, k=1), 0)                     # no weight on later positions
    assert np.allclose(weights.sum(axis=1), 1) and weights[0, 0] == pytest.approx(1.0)


def test_with_a_causal_mask_changing_a_later_token_does_not_change_earlier_outputs():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, 6))
    changed = x.copy()
    changed[4] = rng.normal(size=6)                                  # alter the last position only
    masked_a, _ = self_attention(x, causal_mask(5))
    masked_b, _ = self_attention(changed, causal_mask(5))
    assert np.allclose(masked_a[:4], masked_b[:4])
    unmasked_a, _ = self_attention(x)
    unmasked_b, _ = self_attention(changed)
    assert not np.allclose(unmasked_a[:4], unmasked_b[:4])           # without the mask, the past sees the future


def test_self_attention_has_no_sense_of_order():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(6, 8))
    order = rng.permutation(6)
    output, _ = self_attention(x)
    shuffled, _ = self_attention(x[order])
    assert np.allclose(shuffled, output[order])                      # shuffle the input, the output shuffles the same way


def test_scaling_keeps_scores_from_growing_with_dimension():
    rng = np.random.default_rng(4)
    for d in (16, 256, 4096):
        q, k = rng.normal(size=(200, d)), rng.normal(size=(200, d))
        scaled = (q * k).sum(axis=1) / np.sqrt(d)
        assert scaled.std() == pytest.approx(1.0, abs=0.2)           # unscaled, it would be sqrt(d)
    assert softmax(np.array([1.0, 2.0, 3.0])).sum() == pytest.approx(1.0)


# --- PyTorch parts ---------------------------------------------------------------------------------


def test_numpy_attention_matches_pytorch():
    rng = np.random.default_rng(5)
    q, k, v = rng.normal(size=(3, 8)), rng.normal(size=(5, 8)), rng.normal(size=(5, 8))
    ours, _ = attention(q, k, v)
    theirs = nn.functional.scaled_dot_product_attention(torch.tensor(q), torch.tensor(k), torch.tensor(v))
    assert np.allclose(ours, theirs.numpy())


def test_multi_head_attention_matches_pytorch():
    torch.manual_seed(0)
    ours, theirs = MultiHeadAttention(16, 4), nn.MultiheadAttention(16, 4, batch_first=True)
    with torch.no_grad():                         # PyTorch packs the three projections into one matrix
        theirs.in_proj_weight.copy_(torch.cat([ours.query.weight, ours.key.weight, ours.value.weight]))
        theirs.in_proj_bias.copy_(torch.cat([ours.query.bias, ours.key.bias, ours.value.bias]))
        theirs.out_proj.weight.copy_(ours.out.weight)
        theirs.out_proj.bias.copy_(ours.out.bias)
    x = torch.randn(2, 7, 16)
    mask = torch.tril(torch.ones(7, 7, dtype=torch.bool))
    assert torch.allclose(ours(x), theirs(x, x, x)[0], atol=1e-5)
    assert torch.allclose(ours(x, mask), theirs(x, x, x, attn_mask=~mask)[0], atol=1e-5)


def test_multi_head_shapes_and_parameters():
    layer = MultiHeadAttention(32, 4)
    output, weights = layer(torch.randn(3, 10, 32), return_weights=True)
    assert output.shape == (3, 10, 32) and weights.shape == (3, 4, 10, 10)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3, 4, 10), atol=1e-5)
    assert sum(p.numel() for p in layer.parameters()) == 4 * (32 * 32 + 32)   # independent of sequence length
    with pytest.raises(ValueError):
        MultiHeadAttention(30, 4)


def test_attention_solves_the_long_memory_task_that_defeated_the_lstm():
    accuracy, model = train_remember_first(length=80, steps=200)
    assert accuracy > 0.98
    tokens = torch.randint(0, 4, (1, 80), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        _, weights = model(tokens, return_weights=True)
    # Some head has learned to look from the last position straight at position 0.
    assert weights[0, :, -1, 0].max().item() > 0.5


def test_without_position_information_the_task_is_impossible():
    accuracy, _ = train_remember_first(length=40, positions=False, steps=200)
    assert accuracy < 0.45                         # near the 25% chance level
    model = AttentionClassifier(4, 40)
    assert model(torch.randint(0, 4, (5, 40))).shape == (5, 4)
