import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.linear_model import Ridge

from linear_logistic import LinearRegression, sigmoid, standardize
from linear_logistic_solutions import (OneVsRest, decision_boundary_x2, polynomial_features,
                                       r_squared, ridge_exact)


def test_ridge_matches_scikit_learn_and_shrinks_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 5))
    y = x @ np.array([3.0, -2.0, 0.0, 1.0, 0.5]) + 4.0 + 0.1 * rng.normal(size=60)
    w, b = ridge_exact(x, y, l2=10.0)
    reference = Ridge(alpha=10.0).fit(x, y)
    assert np.allclose(w, reference.coef_) and b == pytest.approx(reference.intercept_)
    assert np.linalg.norm(w) < np.linalg.norm(ridge_exact(x, y, l2=0.0)[0])


def test_polynomial_features_let_a_linear_model_fit_a_curve():
    x = np.linspace(-2, 2, 30)
    y = x ** 2 - 1
    straight = LinearRegression().fit_exact(x[:, None], y)
    curved = LinearRegression().fit_exact(polynomial_features(x, 2), y)
    assert polynomial_features(x, 3).shape == (30, 3)
    assert r_squared(y, straight.predict(x[:, None])) < 0.01       # a line explains nothing here
    assert r_squared(y, curved.predict(polynomial_features(x, 2))) == pytest.approx(1.0)


def test_r_squared():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r_squared(y, y) == 1.0
    assert r_squared(y, np.full(4, 2.5)) == 0.0
    assert r_squared(y, y[::-1]) < 0


def test_one_vs_rest_on_digits():
    data = load_digits()
    order = np.random.default_rng(0).permutation(len(data.target))
    train, test = order[:1400], order[1400:]
    x_train, x_test = standardize(data.data[train], data.data[test])
    model = OneVsRest().fit(x_train, data.target[train], steps=300)
    assert len(model.models_) == 10
    assert np.mean(model.predict(x_test) == data.target[test]) > 0.93


def test_decision_boundary_is_where_probability_is_one_half():
    w, b = np.array([2.0, -1.0]), 0.5
    x2 = decision_boundary_x2(w, b, x1=1.5)
    assert sigmoid(np.array(w[0] * 1.5 + w[1] * x2 + b)) == pytest.approx(0.5)
