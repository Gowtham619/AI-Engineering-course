import numpy as np
import pytest

from p05_autograd import (MLP, SGD, Adam, Linear, Tensor, accuracy, cross_entropy,
                          load_digits_split, train, unbroadcast)


def numerical_gradient(f, array: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central differences: nudge each entry of `array` and re-evaluate f()."""
    grad = np.zeros_like(array)
    for index in np.ndindex(*array.shape):
        original = array[index]
        array[index] = original + h
        up = f()
        array[index] = original - h
        down = f()
        array[index] = original
        grad[index] = (up - down) / (2 * h)
    return grad


def check(build, *shapes: tuple[int, ...], seed: int = 0, positive: bool = False) -> None:
    """Compare autograd with numerical gradients for a scalar-valued expression."""
    rng = np.random.default_rng(seed)
    tensors = [Tensor(rng.uniform(0.5, 2.0, size=s) if positive else rng.normal(size=s))
               for s in shapes]
    build(*tensors).backward()
    for tensor in tensors:
        expected = numerical_gradient(lambda: float(build(*tensors).data), tensor.data)
        assert np.allclose(tensor.grad, expected, atol=1e-5), build


# --- operations ---------------------------------------------------------------------------------

def test_unbroadcast():
    grad = np.ones((5, 3))
    assert unbroadcast(grad, (3,)).tolist() == [5, 5, 5]            # an added leading axis
    assert unbroadcast(grad, (5, 1)).tolist() == [[3]] * 5          # a stretched axis of length 1
    assert unbroadcast(grad, (5, 3)).shape == (5, 3)                # nothing to undo
    assert unbroadcast(grad, ()).item() == 15                       # a scalar used everywhere


def test_elementwise_operations():
    check(lambda a, b: (a + b).sum(), (3, 4), (3, 4))
    check(lambda a, b: (a * b - a / (b * b + 1)).sum(), (3, 4), (3, 4))
    check(lambda a: (a ** 3 - 2 * a + 1 / (a * a + 1)).sum(), (2, 5))
    check(lambda a: (5 - a).sum() + (a * 0.5).mean(), (4,))


def test_broadcasting_gradients():
    check(lambda a, b: (a + b).sum(), (5, 3), (3,))                 # a bias added to a batch
    check(lambda a, b: (a * b).sum(), (5, 3), (5, 1))
    check(lambda a, b: (a * b + b).sum(), (2, 3, 4), (4,))
    check(lambda a, b: (a * b).sum(), (3, 4), ())                   # times a scalar


def test_matmul_and_functions():
    check(lambda a, b: (a @ b).sum(), (3, 4), (4, 2))
    check(lambda a, b: ((a @ b).tanh() * 2).sum(), (5, 3), (3, 2))
    check(lambda a: a.relu().sum(), (4, 4))
    check(lambda a: (a.exp() + a.tanh()).mean(), (3, 3))
    check(lambda a: a.log().sum(), (3, 3), positive=True)


def test_reductions_and_reshape():
    check(lambda a: (a.sum(axis=0) ** 2).sum(), (4, 3))
    check(lambda a: (a.sum(axis=1, keepdims=True) * a).sum(), (4, 3))
    check(lambda a: (a.mean(axis=1) ** 2).sum(), (4, 3))
    check(lambda a: (a.reshape(2, 6) ** 2).mean(), (3, 4))


def test_a_tensor_used_twice_accumulates():
    a = Tensor([1.0, 2.0, 3.0])
    (a * a).sum().backward()
    assert a.grad.tolist() == [2.0, 4.0, 6.0]


def test_backward_needs_a_scalar():
    with pytest.raises(ValueError):
        Tensor(np.ones((2, 2))).backward()


def test_cross_entropy_value_and_gradient():
    rng = np.random.default_rng(1)
    logits, targets = Tensor(rng.normal(size=(6, 4))), np.array([0, 3, 1, 1, 2, 0])
    loss = cross_entropy(logits, targets)
    loss.backward()
    probabilities = np.exp(logits.data) / np.exp(logits.data).sum(axis=1, keepdims=True)
    assert float(loss.data) == pytest.approx(-np.log(probabilities[np.arange(6), targets]).mean())
    expected = probabilities.copy()
    expected[np.arange(6), targets] -= 1
    assert np.allclose(logits.grad, expected / 6)
    numeric = numerical_gradient(lambda: float(cross_entropy(logits, targets).data), logits.data)
    assert np.allclose(logits.grad, numeric, atol=1e-6)


def test_cross_entropy_is_stable_for_large_logits():
    loss = cross_entropy(Tensor([[1000.0, 0.0], [0.0, 1000.0]]), np.array([0, 1]))
    assert np.isfinite(loss.data) and float(loss.data) == pytest.approx(0.0)


def test_whole_network_gradients_match_pytorch():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(8, 5)), rng.integers(0, 3, size=8)
    model = MLP([5, 7, 3], seed=3)
    cross_entropy(model(Tensor(x)), y).backward()

    weights = [torch.tensor(p.data, requires_grad=True) for p in model.parameters()]
    hidden = torch.relu(torch.tensor(x) @ weights[0] + weights[1])
    loss = torch.nn.functional.cross_entropy(hidden @ weights[2] + weights[3], torch.tensor(y))
    loss.backward()
    for ours, theirs in zip(model.parameters(), weights):
        assert np.allclose(ours.grad, theirs.grad.numpy(), atol=1e-10)


# --- layers, optimizers, training ------------------------------------------------------------------

def test_linear_and_mlp_shapes_and_parameters():
    rng = np.random.default_rng(0)
    layer = Linear(4, 3, rng)
    assert layer(Tensor(np.ones((5, 4)))).shape == (5, 3)
    model = MLP([64, 64, 32, 10])
    assert sum(p.data.size for p in model.parameters()) == 64 * 64 + 64 + 64 * 32 + 32 + 32 * 10 + 10
    assert model(Tensor(np.zeros((2, 64)))).shape == (2, 10)


def test_sgd_and_adam_reduce_a_simple_loss():
    for make in (lambda p: SGD(p, 0.1, momentum=0.9), lambda p: Adam(p, 0.1)):
        w = Tensor([5.0, -3.0])
        optimizer = make([w])
        for _ in range(200):
            loss = (w * w).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        assert float((w.data ** 2).sum()) < 1e-3


def test_zero_grad_clears_gradients():
    w = Tensor([1.0, 2.0])
    optimizer = SGD([w], 0.1)
    (w * 3).sum().backward()
    (w * 3).sum().backward()
    assert w.grad.tolist() == [6.0, 6.0]            # accumulated
    optimizer.zero_grad()
    assert w.grad.tolist() == [0.0, 0.0]


def test_mlp_reaches_95_percent_on_digits():
    x_train, y_train, x_test, y_test = load_digits_split()
    model = MLP([64, 64, 32, 10])
    assert accuracy(model, x_test, y_test) < 0.25                   # untrained: near chance
    history = train(model, Adam(model.parameters(), 0.005), x_train, y_train, epochs=12)
    assert history[-1] < 0.1 * history[0]
    assert accuracy(model, x_test, y_test) >= 0.95
