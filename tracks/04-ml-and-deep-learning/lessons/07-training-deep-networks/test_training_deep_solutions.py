import math

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from training_deep import DeepMLP  # noqa: E402
from training_deep_solutions import (apply_init, dead_relu_fraction, diagnose_curve,  # noqa: E402
                                     lr_range_test, rms_norm)


def test_rms_norm():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 8) * 4
    out = rms_norm(x, torch.ones(8))
    assert torch.allclose((out ** 2).mean(dim=-1), torch.ones(3, 5), atol=1e-4)   # unit RMS per example
    assert torch.allclose(rms_norm(x * 10, torch.ones(8)), out, atol=1e-4)        # scale-invariant
    reference = nn.RMSNorm(8)
    assert torch.allclose(rms_norm(x, reference.weight, eps=0.0), reference(x), atol=1e-5)


def test_apply_init_sets_the_requested_scale():
    torch.manual_seed(0)
    model = DeepMLP(20, 400, 2, 5)
    apply_init(model, "he")
    weights = model.blocks[0].linear.weight
    assert weights.std().item() == pytest.approx(math.sqrt(2 / 400), rel=0.05)
    assert model.blocks[0].linear.bias.abs().sum().item() == 0
    apply_init(model, "small")
    assert weights.std().item() == pytest.approx(0.01, rel=0.05)


def test_dead_relu_fraction():
    activations = torch.tensor([[0.0, 1.0, 0.0, 2.0],
                                [0.0, 0.0, 0.0, 3.0],
                                [0.0, 4.0, 0.0, 0.0]])
    assert dead_relu_fraction(activations) == 0.5      # units 0 and 2 never fire


def test_lr_range_test_shows_too_small_good_and_too_large():
    torch.manual_seed(0)
    x, y = torch.randn(64, 20), torch.randint(0, 5, (64,))
    model = DeepMLP(20, 32, 1, 5)
    before = {name: p.clone() for name, p in model.named_parameters()}
    results = lr_range_test(model, x, y, [1e-5, 0.5, 1e4])
    assert results[0.5] < results[1e-5] - 0.1          # the tiny rate barely moves
    assert results[1e4] > results[0.5]                 # the huge rate is worse, or infinite
    assert all(torch.equal(before[name], p) for name, p in model.named_parameters())   # model restored


def test_diagnose_curve():
    assert diagnose_curve([2.3, 2.3, 2.29, 2.3], [2.3, 2.3, 2.3, 2.3], 10) == "not learning"
    assert diagnose_curve([2.3, 1.0, float("nan")], [2.3, 1.1, float("nan")], 10) == "diverged"
    assert diagnose_curve([2.0, 0.8, 0.3, 0.05], [2.0, 0.9, 0.7, 1.4], 10) == "overfitting"
    assert diagnose_curve([2.0, 0.8, 0.4, 0.3], [2.0, 0.9, 0.5, 0.45], 10) == "healthy"
