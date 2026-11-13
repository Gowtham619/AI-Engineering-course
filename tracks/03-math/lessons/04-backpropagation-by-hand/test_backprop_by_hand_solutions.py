import numpy as np
import pytest

from backprop_by_hand import cross_entropy, forward, init_params
from backprop_by_hand_solutions import (backward_relu, backward_with_l2, forward_relu,
                                        loss_with_l2, tiny_graph)


def numeric(loss, params, h=1e-5):
    grads = {}
    for name, value in params.items():
        grad = np.zeros_like(value)
        for index in np.ndindex(*value.shape):
            original = value[index]
            value[index] = original + h
            up = loss()
            value[index] = original - h
            down = loss()
            value[index] = original
            grad[index] = (up - down) / (2 * h)
        grads[name] = grad
    return grads


def test_tiny_graph():
    g = tiny_graph(a=2.0, b=-3.0, c=10.0)
    assert (g["d"], g["e"], g["L"]) == (-6.0, 4.0, 16.0)
    assert g["dL/de"] == 8.0 and g["dL/dc"] == 8.0
    assert g["dL/da"] == -24.0 and g["dL/db"] == 16.0


@pytest.fixture
def batch():
    rng = np.random.default_rng(5)
    return rng.normal(size=(6, 3)), np.array([0, 1, 2, 2, 1, 0])


def test_relu_backward_matches_numerical(batch):
    x, y = batch
    params = init_params(3, 5, 3, seed=6)
    analytic = backward_relu(params, forward_relu(params, x)[1], y)
    expected = numeric(lambda: cross_entropy(forward_relu(params, x)[0], y), params)
    for name in params:
        assert np.allclose(analytic[name], expected[name], atol=1e-7), name


def test_l2_backward_matches_numerical(batch):
    x, y = batch
    params = init_params(3, 5, 3, seed=7)
    analytic = backward_with_l2(params, forward(params, x)[1], y, weight_decay=0.1)
    expected = numeric(lambda: loss_with_l2(params, x, y, 0.1), params)
    for name in params:
        assert np.allclose(analytic[name], expected[name], atol=1e-7), name


def test_l2_penalty_raises_the_loss_and_shrinks_weights(batch):
    x, y = batch
    params = init_params(3, 5, 3, seed=8)
    assert loss_with_l2(params, x, y, 0.1) > loss_with_l2(params, x, y, 0.0)
    plain = backward_with_l2(params, forward(params, x)[1], y, 0.0)
    decayed = backward_with_l2(params, forward(params, x)[1], y, 0.1)
    assert np.allclose(decayed["W1"] - plain["W1"], 0.1 * params["W1"])
    assert np.allclose(decayed["b1"], plain["b1"])
