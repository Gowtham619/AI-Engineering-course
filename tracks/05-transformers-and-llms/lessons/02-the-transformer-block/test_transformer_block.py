import pytest

torch = pytest.importorskip("torch")

from aicourse import tinygpt  # noqa: E402
from transformer_block import (MLP, Block, CausalSelfAttention, block_parameters, rotary,  # noqa: E402
                               silence, sinusoidal_positions)


def test_sinusoidal_positions():
    encoding = sinusoidal_positions(40, 16)
    assert encoding.shape == (40, 16) and encoding.abs().max() <= 1
    assert torch.allclose(encoding[0, 0::2], torch.zeros(8)) and torch.allclose(encoding[0, 1::2], torch.ones(8))
    assert len({tuple(row.tolist()) for row in encoding}) == 40                 # every position distinct


def test_rotary_is_a_rotation():
    torch.manual_seed(0)
    x = torch.randn(2, 10, 16)
    rotated = rotary(x)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)     # lengths unchanged
    assert torch.allclose(rotated[:, 0], x[:, 0])                              # position 0 is not rotated
    assert not torch.allclose(rotated[:, 5], x[:, 5])


def test_rotary_scores_depend_only_on_relative_position():
    torch.manual_seed(0)
    q = torch.randn(1, 1, 8).expand(1, 20, 8)          # the same query content at every position
    k = torch.randn(1, 1, 8).expand(1, 20, 8)
    scores = rotary(q) @ rotary(k).transpose(-2, -1)   # (1, 20, 20)
    three_apart = [scores[0, i, i + 3].item() for i in range(17)]
    assert max(three_apart) - min(three_apart) < 1e-4            # same offset, same score, anywhere
    assert abs(scores[0, 0, 3].item() - scores[0, 0, 7].item()) > 1e-3   # a different offset differs


def test_attention_cannot_see_the_future():
    torch.manual_seed(0)
    layer = CausalSelfAttention(16, 4)
    x = torch.randn(1, 6, 16)
    _, weights = layer(x, return_weights=True)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 4, 6), atol=1e-5)
    assert torch.equal(torch.triu(weights, diagonal=1), torch.zeros_like(weights))
    changed = x.clone()
    changed[0, 5] = torch.randn(16)                    # alter the last token
    assert torch.allclose(layer(x)[:, :5], layer(changed)[:, :5], atol=1e-6)


def test_mlp_treats_every_position_independently():
    torch.manual_seed(0)
    mlp = MLP(16)
    x = torch.randn(1, 5, 16)
    changed = x.clone()
    changed[0, 2] = torch.randn(16)
    out, out_changed = mlp(x), mlp(changed)
    assert torch.allclose(out[0, [0, 1, 3, 4]], out_changed[0, [0, 1, 3, 4]])   # the others are untouched
    assert not torch.allclose(out[0, 2], out_changed[0, 2])
    assert mlp.up.weight.shape == (64, 16)                                      # four times wider inside


@pytest.mark.parametrize("pre_norm", [True, False])
def test_block_keeps_the_shape_and_respects_causality(pre_norm):
    torch.manual_seed(0)
    block = Block(32, 4, pre_norm)
    x = torch.randn(2, 7, 32)
    assert block(x).shape == x.shape
    changed = x.clone()
    changed[:, 6] = torch.randn(2, 32)
    assert torch.allclose(block(x)[:, :6], block(changed)[:, :6], atol=1e-5)


def test_a_silent_pre_norm_block_is_the_identity():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 32)
    pre, post = Block(32, 4, pre_norm=True), Block(32, 4, pre_norm=False)
    silence(pre)
    silence(post)
    assert torch.equal(pre(x), x)                      # the stream passes through untouched
    assert not torch.allclose(post(x), x, atol=0.1)    # post-norm always rescales it


def test_block_parameter_formula_matches_the_real_count():
    for d_model in (32, 96):
        block = Block(d_model, 4)
        assert sum(p.numel() for p in block.parameters()) == block_parameters(d_model)["total"]
    gpt2 = block_parameters(768)
    assert gpt2["total"] == 7_087_872                  # one block of GPT-2 small
    assert gpt2["mlp"] == pytest.approx(2 * gpt2["attention"], rel=0.01)   # the MLP holds two thirds


def test_explicit_block_matches_the_shared_implementation():
    torch.manual_seed(0)
    config = tinygpt.GPTConfig(vocab_size=50, d_model=32, n_head=4)
    shared, explicit = tinygpt.Block(config), Block(32, 4)
    explicit.load_state_dict(shared.state_dict())      # same parameter names, same shapes
    x = torch.randn(2, 9, 32)
    shared.eval()
    assert torch.allclose(explicit(x), shared(x), atol=1e-5)


def test_rotary_attention_runs_without_position_embeddings():
    torch.manual_seed(0)
    layer = CausalSelfAttention(16, 4, use_rotary=True)
    x = torch.randn(1, 1, 16).expand(1, 6, 16)         # identical tokens: only position can differ
    _, weights = layer(x, return_weights=True)
    plain = CausalSelfAttention(16, 4)
    _, plain_weights = plain(x, return_weights=True)
    assert torch.allclose(plain_weights[0, 0, 5], torch.full((6,), 1 / 6), atol=1e-5)   # no way to tell them apart
    assert not torch.allclose(weights[0, 0, 5], torch.full((6,), 1 / 6), atol=1e-3)     # RoPE can
