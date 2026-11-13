import numpy as np
import pytest

from derivatives import gradient, gradient_check, jacobian
from derivatives_solutions import (directional_derivative, linear_regression_gradient, mse_gradient,
                                   softmax, softmax_jacobian)


def test_mse_gradient():
    predictions, targets = np.array([1.0, 2.0, 5.0]), np.array([1.0, 4.0, 2.0])
    loss = lambda p: float(np.mean((p - targets) ** 2))
    assert gradient_check(loss, mse_gradient(predictions, targets), predictions) < 1e-8
    assert mse_gradient(targets, targets).tolist() == [0.0, 0.0, 0.0]


def test_softmax_jacobian():
    z = np.array([1.0, 2.0, 0.5])
    analytic = softmax_jacobian(z)
    assert np.allclose(analytic, jacobian(softmax, z), atol=1e-8)
    assert np.allclose(analytic.sum(axis=0), 0)   # probabilities sum to 1, so changes sum to 0
    assert (np.diag(analytic) > 0).all()          # raising a logit raises its own probability


def test_linear_regression_gradient():
    rng = np.random.default_rng(0)
    x, true_w = rng.normal(size=(30, 3)), np.array([2.0, -1.0, 0.5])
    y = x @ true_w
    w = np.zeros(3)
    loss = lambda v: float(np.mean((x @ v - y) ** 2))
    assert gradient_check(loss, linear_regression_gradient(w, x, y), w) < 1e-8
    assert np.allclose(linear_regression_gradient(true_w, x, y), 0)   # zero at the solution


def test_directional_derivative():
    grad = gradient(lambda v: v[0] ** 2 + v[1] ** 2, np.array([3.0, 4.0]))   # [6, 8]
    assert directional_derivative(grad, grad) == pytest.approx(10.0)          # steepest: its length
    assert directional_derivative(grad, np.array([-4.0, 3.0])) == pytest.approx(0.0, abs=1e-8)   # along a contour
    assert directional_derivative(grad, -grad) == pytest.approx(-10.0)
