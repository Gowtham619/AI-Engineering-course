import math

import numpy as np
import pytest

from derivatives import (chain, derivative, gradient, gradient_check, jacobian, loss_and_gradient,
                         relu, relu_derivative, sigmoid, sigmoid_derivative, tanh_derivative)


def test_derivative_of_simple_functions():
    assert derivative(lambda x: x ** 2, 3.0) == pytest.approx(6.0)          # 2x
    assert derivative(lambda x: x ** 3, 2.0) == pytest.approx(12.0)         # 3x^2
    assert derivative(math.exp, 1.0) == pytest.approx(math.e)               # e^x is its own slope
    assert derivative(math.log, 4.0) == pytest.approx(0.25)                 # 1/x
    assert derivative(lambda x: 5.0, 2.0) == 0                              # constants do not change


def test_central_difference_beats_one_sided():
    f, x, h, true = (lambda x: x ** 3), 2.0, 1e-3, 12.0
    one_sided = (f(x + h) - f(x)) / h
    assert abs(derivative(f, x, h) - true) < abs(one_sided - true) / 1000


def test_gradient_of_a_two_variable_function():
    # f(x, y) = x^2 * y + 3y   ->   df/dx = 2xy,  df/dy = x^2 + 3
    f = lambda v: v[0] ** 2 * v[1] + 3 * v[1]
    assert np.allclose(gradient(f, np.array([2.0, 5.0])), [20.0, 7.0])


def test_gradient_points_uphill_and_is_zero_at_the_minimum():
    bowl = lambda v: (v[0] - 1) ** 2 + (v[1] + 2) ** 2
    assert np.allclose(gradient(bowl, np.array([1.0, -2.0])), [0.0, 0.0], atol=1e-8)
    point = np.array([3.0, 0.0])
    g = gradient(bowl, point)
    assert bowl(point - 0.1 * g) < bowl(point) < bowl(point + 0.1 * g)


def test_jacobian_of_a_linear_map_is_its_matrix():
    w = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.allclose(jacobian(lambda v: w @ v, np.array([0.3, -1.0, 2.0])), w)


@pytest.mark.parametrize("function, analytic", [
    (sigmoid, sigmoid_derivative), (np.tanh, tanh_derivative), (relu, relu_derivative),
])
def test_activation_derivatives_match_numerical_ones(function, analytic):
    for x in (-2.0, -0.5, 0.7, 3.0):
        numeric = derivative(lambda v: float(function(np.array(v))), x)
        assert float(analytic(np.array(x))) == pytest.approx(numeric, abs=1e-6)


def test_sigmoid_slope_is_largest_at_zero_and_vanishes_far_away():
    assert sigmoid_derivative(np.array(0.0)) == 0.25
    assert sigmoid_derivative(np.array(10.0)) < 1e-4       # the "vanishing gradient"


def test_chain_rule():
    # d/dx sin(x^2) = cos(x^2) * 2x
    result = chain(math.cos, lambda x: x ** 2, lambda x: 2 * x, 1.5)
    assert result == pytest.approx(derivative(lambda x: math.sin(x ** 2), 1.5))


def test_neuron_gradients_match_numerical_ones():
    w, b, x, y = 0.5, -0.2, 2.0, 1.0
    loss, dw, db = loss_and_gradient(w, b, x, y)
    assert loss == pytest.approx(0.0962, abs=1e-4)
    assert dw == pytest.approx(derivative(lambda v: loss_and_gradient(v, b, x, y)[0], w))
    assert db == pytest.approx(derivative(lambda v: loss_and_gradient(w, v, x, y)[0], b))
    assert dw < 0   # the output is below the target, so increasing w lowers the loss


def test_gradient_check_tells_right_from_wrong():
    f = lambda v: float(np.sum(v ** 3))
    x = np.array([1.0, -2.0, 0.5])
    assert gradient_check(f, 3 * x ** 2, x) < 1e-8          # correct derivation
    assert gradient_check(f, 2 * x ** 2, x) > 0.1           # a wrong coefficient is caught
