import math

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from training_deep import (DeepMLP, activation_scale_by_layer, batch_norm, clipped_step,  # noqa: E402
                           expected_initial_loss, gradient_norm_by_block, init_std, layer_norm,
                           overfit_one_batch)


def test_bad_initialization_makes_the_signal_vanish_or_explode():
    small, large = activation_scale_by_layer("small"), activation_scale_by_layer("large")
    assert small[-1] < 1e-15                         # the signal has died after 20 layers
    assert large[-1] > 1e15                          # or blown up
    assert all(b < a for a, b in zip(small, small[1:]))
    assert all(b > a for a, b in zip(large, large[1:]))


def test_he_initialization_keeps_relu_activations_steady():
    he = activation_scale_by_layer("he")
    assert all(0.5 < s < 1.2 for s in he)
    xavier = activation_scale_by_layer("xavier")     # the right scheme for tanh, too small for ReLU
    assert xavier[-1] < 0.01 * xavier[0]


def test_xavier_suits_tanh():
    xavier = activation_scale_by_layer("xavier", activation="tanh")
    assert xavier[-1] > 0.1                          # still alive after 20 layers
    assert activation_scale_by_layer("small", activation="tanh")[-1] < 1e-10
    assert init_std("he", 200) == pytest.approx(0.1) and init_std("xavier", 100) == pytest.approx(0.1)


def test_layer_norm_matches_pytorch():
    torch.manual_seed(0)
    x = torch.randn(4, 7, 16) * 5 + 3
    reference = nn.LayerNorm(16)
    with torch.no_grad():
        reference.weight.uniform_(0.5, 1.5)
        reference.bias.uniform_(-1, 1)
    ours = layer_norm(x, reference.weight, reference.bias)
    assert torch.allclose(ours, reference(x), atol=1e-6)
    plain = layer_norm(x, torch.ones(16), torch.zeros(16))
    assert torch.allclose(plain.mean(dim=-1), torch.zeros(4, 7), atol=1e-5)    # per example: mean 0
    assert torch.allclose(plain.std(dim=-1, unbiased=False), torch.ones(4, 7), atol=1e-3)


def test_batch_norm_matches_pytorch_in_both_modes():
    torch.manual_seed(0)
    reference = nn.BatchNorm1d(6)
    weight, bias = reference.weight.detach(), reference.bias.detach()
    running_mean, running_var = torch.zeros(6), torch.ones(6)
    for _ in range(3):                                               # three training batches
        x = torch.randn(32, 6) * 2 + 1
        reference.train()
        assert torch.allclose(batch_norm(x, weight, bias, running_mean, running_var, training=True),
                              reference(x), atol=1e-5)
    assert torch.allclose(running_mean, reference.running_mean, atol=1e-6)
    assert torch.allclose(running_var, reference.running_var, atol=1e-6)
    reference.eval()
    x = torch.randn(5, 6)
    assert torch.allclose(batch_norm(x, weight, bias, running_mean, running_var, training=False),
                          reference(x), atol=1e-5)


def test_batch_norm_output_depends_on_the_batch_in_training_but_not_in_evaluation():
    torch.manual_seed(0)
    weight, bias = torch.ones(3), torch.zeros(3)
    mean, var = torch.zeros(3), torch.ones(3)
    example, others_a, others_b = torch.randn(1, 3), torch.randn(7, 3), torch.randn(7, 3) + 5
    out = lambda others, training: batch_norm(torch.cat([example, others]), weight, bias,
                                              mean.clone(), var.clone(), training)[0]
    assert not torch.allclose(out(others_a, True), out(others_b, True))
    assert torch.allclose(out(others_a, False), out(others_b, False))


@pytest.fixture(scope="module")
def batch():
    torch.manual_seed(0)
    return torch.randn(64, 20), torch.randint(0, 5, (64,))


def test_gradients_vanish_in_a_deep_plain_network_and_survive_with_skip_connections(batch):
    x, y = batch
    torch.manual_seed(1)
    plain = gradient_norm_by_block(DeepMLP(20, 64, 30, 5), x, y)
    torch.manual_seed(1)
    residual = gradient_norm_by_block(DeepMLP(20, 64, 30, 5, residual=True), x, y)
    assert plain[0] < 1e-4 * plain[-1]                # the first block gets almost no signal
    assert 0.1 < residual[0] / residual[-1] < 10      # all blocks get a similar signal


def test_a_plain_deep_network_cannot_even_fit_one_batch(batch):
    x, y = batch
    torch.manual_seed(1)
    plain = overfit_one_batch(DeepMLP(20, 64, 30, 5), x, y, steps=150)
    torch.manual_seed(1)
    fixed = overfit_one_batch(DeepMLP(20, 64, 30, 5, residual=True, norm=True), x, y, steps=150)
    assert plain > 1.0                                # barely below ln(5) = 1.61
    assert fixed < 0.01


def test_a_shallow_network_passes_the_one_batch_check(batch):
    x, y = batch
    torch.manual_seed(1)
    assert overfit_one_batch(DeepMLP(20, 64, 2, 5), x, y) < 0.01


def test_initial_loss_is_ln_of_the_number_of_classes(batch):
    x, y = batch
    torch.manual_seed(0)
    model = DeepMLP(20, 64, 2, 5)
    with torch.no_grad():
        model.last.weight.zero_()                      # a model with no opinion yet
        model.last.bias.zero_()
    assert nn.functional.cross_entropy(model(x), y).item() == pytest.approx(expected_initial_loss(5))
    assert expected_initial_loss(50_000) == pytest.approx(10.82, abs=0.01)


def test_gradient_clipping_caps_the_gradient_norm():
    torch.manual_seed(0)
    model = nn.Linear(10, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)       # lr 0: look at gradients only
    loss = (model(torch.randn(8, 10) * 100) ** 2).mean()          # huge inputs, huge gradients
    before = clipped_step(model, optimizer, loss, max_norm=1.0)
    after = math.sqrt(sum(p.grad.norm().item() ** 2 for p in model.parameters()))
    assert before > 100 and after == pytest.approx(1.0, abs=1e-4)
