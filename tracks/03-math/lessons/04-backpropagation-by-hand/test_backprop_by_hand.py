import numpy as np
import pytest

from backprop_by_hand import (XOR_X, XOR_Y, backward, cross_entropy, forward, init_params,
                              numerical_gradients, predict, softmax, train)


@pytest.fixture
def batch():
    rng = np.random.default_rng(1)
    return rng.normal(size=(5, 3)), np.array([0, 2, 1, 1, 0])


def test_forward_shapes_and_probabilities(batch):
    x, _ = batch
    p, cache = forward(init_params(3, 4, 3), x)
    assert p.shape == (5, 3) and cache["h"].shape == (5, 4)
    assert np.allclose(p.sum(axis=1), 1) and (p > 0).all()


def test_cross_entropy_values():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert cross_entropy(p, np.array([0, 2])) == pytest.approx(-(np.log(0.7) + np.log(0.8)) / 2)
    confident_and_wrong = np.array([[0.01, 0.99]])
    assert cross_entropy(confident_and_wrong, np.array([0])) > 4      # heavily punished
    uniform = np.full((1, 10), 0.1)
    assert cross_entropy(uniform, np.array([3])) == pytest.approx(np.log(10))


def test_each_gradient_has_the_shape_of_its_parameter(batch):
    x, y = batch
    params = init_params(3, 4, 3)
    grads = backward(params, forward(params, x)[1], y)
    assert {name: g.shape for name, g in grads.items()} == {
        name: value.shape for name, value in params.items()}


def test_backward_matches_numerical_gradients(batch):
    x, y = batch
    params = init_params(3, 4, 3, seed=2)
    analytic = backward(params, forward(params, x)[1], y)
    numeric = numerical_gradients(params, x, y)
    for name in params:
        difference = np.linalg.norm(analytic[name] - numeric[name])
        scale = np.linalg.norm(analytic[name]) + np.linalg.norm(numeric[name])
        assert difference / scale < 1e-7, name


def test_a_gradient_step_lowers_the_loss(batch):
    x, y = batch
    params = init_params(3, 4, 3, seed=3)
    p, cache = forward(params, x)
    before = cross_entropy(p, y)
    grads = backward(params, cache, y)
    for name in params:
        params[name] -= 0.1 * grads[name]
    assert cross_entropy(forward(params, x)[0], y) < before


def test_output_gradient_is_probabilities_minus_one_hot():
    # With no hidden contribution to worry about, check the famous shortcut directly.
    z = np.array([[2.0, 1.0, 0.1]])
    y = np.array([0])
    p = softmax(z)
    numeric = np.zeros(3)
    for j in range(3):
        step = np.zeros((1, 3))
        step[0, j] = 1e-5
        numeric[j] = (cross_entropy(softmax(z + step), y) - cross_entropy(softmax(z - step), y)) / 2e-5
    assert np.allclose(numeric, p[0] - np.array([1.0, 0.0, 0.0]), atol=1e-8)


def test_network_learns_xor():
    params, losses = train(XOR_X, XOR_Y)
    assert losses[0] > 0.5 and losses[-1] < 0.02
    assert predict(params, XOR_X).tolist() == [0, 1, 1, 0]


def test_without_a_hidden_nonlinearity_xor_cannot_be_learned():
    # A single linear layer + softmax can only draw a straight boundary.
    rng = np.random.default_rng(0)
    w, b = rng.normal(size=(2, 2)), np.zeros(2)
    for _ in range(5000):
        p = softmax(XOR_X @ w + b)
        dz = p.copy()
        dz[np.arange(4), XOR_Y] -= 1
        w -= 0.5 * XOR_X.T @ dz / 4
        b -= 0.5 * dz.sum(axis=0) / 4
    accuracy = (softmax(XOR_X @ w + b).argmax(axis=1) == XOR_Y).mean()
    assert accuracy <= 0.75
