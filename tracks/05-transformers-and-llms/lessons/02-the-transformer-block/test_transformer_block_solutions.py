import pytest

torch = pytest.importorskip("torch")

from aicourse.tinygpt import GPT, GPTConfig  # noqa: E402
from transformer_block import MLP, Block  # noqa: E402
from transformer_block_solutions import ModernBlock, SwiGLU, model_parameters, write_sizes  # noqa: E402


def test_model_parameters_reproduces_gpt2_small():
    counts = model_parameters(vocab_size=50_257, context=1024, d_model=768, n_layer=12)
    assert counts["token_embedding"] == 38_597_376
    assert counts["blocks"] == 85_054_464
    assert counts["total"] == 124_439_808                    # the well-known "124M"
    untied = model_parameters(50_257, 1024, 768, 12, tied=False)
    assert untied["total"] - counts["total"] == 38_597_376   # what weight tying saves


def test_model_parameters_matches_the_course_model():
    config = GPTConfig(vocab_size=512, context=64, n_layer=3, n_head=4, d_model=96)
    assert GPT(config).n_parameters() == model_parameters(512, 64, 96, 3)["total"] == 391_008


def test_swiglu_has_about_as_many_parameters_as_the_plain_mlp():
    count = lambda module: sum(p.numel() for p in module.parameters())
    assert count(SwiGLU(96)) == pytest.approx(count(MLP(96)), rel=0.02)
    assert SwiGLU(96)(torch.randn(2, 5, 96)).shape == (2, 5, 96)


def test_modern_block_is_causal_and_knows_token_order():
    torch.manual_seed(0)
    modern, plain = ModernBlock(32, 4), Block(32, 4)
    x = torch.randn(1, 6, 32)
    changed = x.clone()
    changed[0, 5] = torch.randn(32)
    assert torch.allclose(modern(x)[:, :5], modern(changed)[:, :5], atol=1e-5)      # causal

    # Swap two earlier tokens and look at the last position's output.
    swapped = x.clone()
    swapped[0, [1, 3]] = x[0, [3, 1]]
    assert torch.allclose(plain(x)[0, 5], plain(swapped)[0, 5], atol=1e-5)          # no positions: order is invisible
    assert not torch.allclose(modern(x)[0, 5], modern(swapped)[0, 5], atol=1e-4)    # rotary positions: it is not


def test_write_sizes():
    torch.manual_seed(0)
    sizes = write_sizes(Block(32, 4), torch.randn(2, 8, 32))
    assert set(sizes) == {"attention", "mlp"} and all(0 < v < 5 for v in sizes.values())
