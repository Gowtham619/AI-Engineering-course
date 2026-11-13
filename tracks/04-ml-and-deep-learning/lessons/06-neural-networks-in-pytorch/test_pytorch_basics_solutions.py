import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from pytorch_basics import MLP, evaluate, load_digits_split, make_loader, set_seed  # noqa: E402
from pytorch_basics_solutions import (ManualLinear, fit_with_early_stopping, gradient_norms,  # noqa: E402
                                      manual_sgd_step, predict_proba)


def test_manual_linear_matches_nn_linear():
    set_seed(0)
    ours, theirs = ManualLinear(5, 3), nn.Linear(5, 3)
    with torch.no_grad():
        theirs.weight.copy_(ours.weight)
        theirs.bias.copy_(ours.bias)
    x = torch.randn(4, 5)
    assert torch.allclose(ours(x), theirs(x))
    assert [p.shape for p in ours.parameters()] == [(3, 5), (3,)]


def test_manual_sgd_step_matches_the_optimizer():
    set_seed(0)
    a, b = nn.Linear(4, 2), nn.Linear(4, 2)
    b.load_state_dict(a.state_dict())
    x, y = torch.randn(8, 4), torch.randn(8, 2)
    optimizer = torch.optim.SGD(a.parameters(), lr=0.1)
    for model in (a, b):
        nn.functional.mse_loss(model(x), y).backward()
    optimizer.step()
    manual_sgd_step(b.parameters(), 0.1)
    assert torch.allclose(a.weight, b.weight) and torch.allclose(a.bias, b.bias)


def test_predict_proba():
    set_seed(0)
    model = MLP([6, 8, 3], dropout=0.5)
    probabilities = predict_proba(model, torch.randn(5, 6))
    assert probabilities.shape == (5, 3) and torch.allclose(probabilities.sum(dim=1), torch.ones(5))
    assert not probabilities.requires_grad and not model.training


def test_early_stopping_stops_before_the_limit():
    (x_train, y_train), (x_val, y_val), _ = load_digits_split()
    set_seed(0)
    train_loader = make_loader(x_train[:300], y_train[:300], 32, shuffle=True)   # little data: overfits fast
    val_loader = make_loader(x_val, y_val, 256, shuffle=False)
    model = MLP([64, 128, 10])
    epochs = fit_with_early_stopping(model, train_loader, val_loader, max_epochs=200, patience=5,
                                     learning_rate=1e-2)
    assert 5 < epochs < 200
    assert evaluate(model, val_loader, nn.CrossEntropyLoss(), torch.device("cpu"))[1] > 0.9


def test_gradient_norms():
    set_seed(0)
    model = MLP([4, 8, 2])
    assert gradient_norms(model) == {}                       # nothing before a backward pass
    nn.functional.cross_entropy(model(torch.randn(6, 4)), torch.tensor([0, 1, 0, 1, 1, 0])).backward()
    norms = gradient_norms(model)
    assert set(norms) == {"net.0.weight", "net.0.bias", "net.3.weight", "net.3.bias"}
    assert all(value > 0 for value in norms.values())
