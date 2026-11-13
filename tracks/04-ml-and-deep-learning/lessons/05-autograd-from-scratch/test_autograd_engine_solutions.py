import math

import pytest

from autograd_engine import MLP, Value
from autograd_engine_solutions import describe, graph_size, sgd_step, sigmoid, softmax_cross_entropy


def test_sigmoid_value_and_gradient():
    x = Value(0.5)
    out = sigmoid(x) * 3
    out.backward()
    s = 1 / (1 + math.exp(-0.5))
    assert out.data == pytest.approx(3 * s)
    assert x.grad == pytest.approx(3 * s * (1 - s))


def test_graph_size_and_description():
    a, b = Value(2.0), Value(3.0)
    out = (a * b + a).tanh()
    assert graph_size(out) == (5, 5)             # a, b, a*b, sum, tanh; five input links
    lines = describe(out)
    assert len(lines) == 5 and lines[-1].startswith("v4 = tanh(v3)")
    assert sum("*" in line for line in lines) == 1


def test_a_network_builds_a_large_graph():
    nodes, _ = graph_size(MLP([2, 8, 1])([1.0, 2.0])[0])
    assert nodes > 60                             # for 33 parameters and one input


def test_softmax_cross_entropy_gradient_is_probabilities_minus_one_hot():
    logits = [Value(2.0), Value(1.0), Value(0.1)]
    loss = softmax_cross_entropy(logits, target=0)
    loss.backward()
    exps = [math.exp(v) for v in (2.0, 1.0, 0.1)]
    probabilities = [e / sum(exps) for e in exps]
    assert loss.data == pytest.approx(-math.log(probabilities[0]))
    expected = [probabilities[0] - 1, probabilities[1], probabilities[2]]
    assert [v.grad for v in logits] == pytest.approx(expected)


def test_sgd_step_with_momentum():
    p = Value(1.0)
    velocities = [0.0]
    for expected in (0.9, 0.71, 0.439):       # the same gradient each time: steps 0.1, 0.19, 0.271
        p.grad = 1.0
        sgd_step([p], learning_rate=0.1, momentum=0.9, velocities=velocities)
        assert p.data == pytest.approx(expected)
