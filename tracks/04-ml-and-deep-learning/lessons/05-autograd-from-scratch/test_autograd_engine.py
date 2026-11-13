import math

import pytest

from autograd_engine import MLP, Neuron, Value, train


def numerical(f, inputs: list[float], h: float = 1e-6) -> list[float]:
    """Central-difference derivative of f with respect to each input."""
    grads = []
    for i in range(len(inputs)):
        up, down = list(inputs), list(inputs)
        up[i] += h
        down[i] -= h
        grads.append((f(*up) - f(*down)) / (2 * h))
    return grads


def autograd(f, inputs: list[float]) -> list[float]:
    values = [Value(x) for x in inputs]
    f(*values).backward()
    return [v.grad for v in values]


def test_the_hand_worked_graph_from_lesson_3_4():
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    loss = (a * b + c) ** 2
    loss.backward()
    assert loss.data == 16.0
    assert (a.grad, b.grad, c.grad) == (-24.0, 16.0, 8.0)


def test_a_value_used_twice_collects_both_gradients():
    a = Value(3.0)
    (a * a).backward()                       # d(a^2)/da = 2a
    assert a.grad == 6.0
    b = Value(2.0)
    (b * 3 + b * b + b).backward()           # 3 + 2b + 1
    assert b.grad == 8.0


def test_arithmetic_with_plain_numbers_on_either_side():
    x = Value(4.0)
    assert (x + 1).data == (1 + x).data == 5.0
    assert (x - 1).data == 3.0 and (1 - x).data == -3.0
    assert (x * 2).data == (2 * x).data == 8.0
    assert (x / 2).data == 2.0 and (2 / x).data == 0.5
    assert (-x).data == -4.0 and (x ** 0.5).data == 2.0


@pytest.mark.parametrize("f, inputs", [
    (lambda a, b: a * b + a / b - b ** 3, [1.5, -0.7]),
    (lambda a, b: (a + b).tanh() * a, [0.3, 0.9]),
    (lambda a, b: (a * b).exp() + (a * a + 1).log(), [0.4, -1.2]),
    (lambda a, b: (a - b).relu() + (b - a).relu() * 2, [0.2, 1.1]),
    (lambda a, b: (a * 2 + b) / (b * b + 1) - 3 / a, [2.0, 0.5]),
])
def test_gradients_match_numerical_ones(f, inputs):
    numeric = numerical(lambda *xs: f(*[Value(x) for x in xs]).data, inputs)
    assert autograd(f, inputs) == pytest.approx(numeric, abs=1e-5)


def test_gradients_match_pytorch():
    torch = pytest.importorskip("torch")

    def expression(a, b, c):
        return ((a * b + c).tanh() * b - (a / c) ** 2 + (b * b + 1).log()).relu()

    inputs = [0.7, -1.3, 2.1]
    tensors = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in inputs]
    expression(*tensors).backward()
    assert autograd(expression, inputs) == pytest.approx([t.grad.item() for t in tensors], abs=1e-10)


def test_backward_visits_shared_nodes_once_in_a_valid_order():
    # d is used by two later nodes; its gradient must be complete before it is passed on.
    a = Value(2.0)
    d = a * 3                    # 6
    out = d * d + d              # 42;  d(out)/dd = 2d + 1 = 13;  d(out)/da = 39
    out.backward()
    assert d.grad == 13.0 and a.grad == 39.0


def test_gradients_accumulate_until_zeroed():
    model = MLP([2, 3, 1])
    loss = model([1.0, -1.0])[0] ** 2
    loss.backward()
    first = [p.grad for p in model.parameters()]
    (model([1.0, -1.0])[0] ** 2).backward()                 # a second backward without zeroing
    assert [p.grad for p in model.parameters()] == pytest.approx([2 * g for g in first])
    model.zero_grad()
    assert all(p.grad == 0.0 for p in model.parameters())


def test_neuron_and_parameter_counts():
    import random
    neuron = Neuron(3, random.Random(0))
    assert len(neuron.parameters()) == 4
    assert -1 <= neuron([1.0, 2.0, 3.0]).data <= 1            # tanh output
    assert len(MLP([2, 8, 1]).parameters()) == (2 * 8 + 8) + (8 * 1 + 1) == 33
    assert len(MLP([3, 4, 4, 2]).parameters()) == 16 + 20 + 10


def test_training_learns_xor():
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [-1.0, 1.0, 1.0, -1.0]
    model = MLP([2, 8, 1])
    losses = train(model, xs, ys)
    assert losses[0] > 0.5 and losses[-1] < 0.01
    assert [math.copysign(1, model(x)[0].data) for x in xs] == ys
