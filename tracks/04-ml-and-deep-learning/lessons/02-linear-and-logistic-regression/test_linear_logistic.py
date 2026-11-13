import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.linear_model import LinearRegression as SklearnLinear

from linear_logistic import (LinearRegression, LogisticRegression, SoftmaxRegression, sigmoid,
                             softmax, standardize)


def split(n, seed=0):
    order = np.random.default_rng(seed).permutation(n)
    return order[: int(0.8 * n)], order[int(0.8 * n):]


def test_standardize_uses_training_statistics():
    train, test = np.array([[0.0], [2.0]]), np.array([[4.0]])
    scaled_train, scaled_test = standardize(train, test)
    assert scaled_train.ravel().tolist() == [-1.0, 1.0] and scaled_test.ravel().tolist() == [3.0]


def test_linear_regression_recovers_a_perfect_line():
    x, y = np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([3.0, 5.0, 7.0, 9.0])   # y = 2x + 1
    model = LinearRegression().fit_exact(x, y)
    assert model.w[0] == pytest.approx(2.0) and model.b == pytest.approx(1.0)
    assert model.predict(np.array([[10.0]]))[0] == pytest.approx(21.0)


def test_exact_solution_matches_scikit_learn_and_gradient_descent_approaches_it():
    data = load_diabetes()
    (x,) = standardize(data.data)
    exact = LinearRegression().fit_exact(x, data.target)
    reference = SklearnLinear().fit(x, data.target)
    assert np.allclose(exact.w, reference.coef_) and exact.b == pytest.approx(reference.intercept_)

    descent = LinearRegression().fit(x, data.target, steps=5000)
    assert descent.losses[-1] < 0.1 * descent.losses[0]
    assert all(b <= a + 1e-9 for a, b in zip(descent.losses, descent.losses[1:]))   # never goes up
    exact_loss = np.mean((exact.predict(x) - data.target) ** 2)
    assert descent.losses[-1] == pytest.approx(exact_loss, rel=1e-3)


def test_linear_regression_beats_predicting_the_mean():
    data = load_diabetes()
    train, test = split(len(data.target))
    x_train, x_test = standardize(data.data[train], data.data[test])
    model = LinearRegression().fit(x_train, data.target[train])
    error = np.sqrt(np.mean((model.predict(x_test) - data.target[test]) ** 2))
    baseline = np.sqrt(np.mean((data.target[train].mean() - data.target[test]) ** 2))
    assert error < 0.85 * baseline


def test_sigmoid():
    assert sigmoid(np.array(0.0)) == 0.5
    assert sigmoid(np.array(10.0)) > 0.9999 and sigmoid(np.array(-10.0)) < 0.0001
    assert sigmoid(np.array(2.0)) + sigmoid(np.array(-2.0)) == pytest.approx(1.0)


def test_logistic_regression_starts_at_ln2_and_learns():
    data = load_breast_cancer()
    train, test = split(len(data.target))
    x_train, x_test = standardize(data.data[train], data.data[test])
    model = LogisticRegression().fit(x_train, data.target[train])
    assert model.losses[0] == pytest.approx(np.log(2))       # zero weights predict 0.5 for everything
    assert model.losses[-1] < 0.1
    assert np.mean(model.predict(x_test) == data.target[test]) > 0.95
    probabilities = model.predict_proba(x_test)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_threshold_trades_precision_for_recall():
    data = load_breast_cancer()
    train, test = split(len(data.target))
    x_train, x_test = standardize(data.data[train], data.data[test])
    model = LogisticRegression().fit(x_train, data.target[train])
    y = data.target[test]

    def precision_recall(threshold):
        predicted = model.predict(x_test, threshold)
        return (y[predicted == 1] == 1).mean(), predicted[y == 1].mean()

    strict, lenient = precision_recall(0.9), precision_recall(0.1)
    assert strict[0] >= lenient[0] and strict[1] <= lenient[1]


def test_l2_penalty_shrinks_the_weights():
    data = load_breast_cancer()
    (x,) = standardize(data.data)
    plain = LogisticRegression().fit(x, data.target)
    penalized = LogisticRegression().fit(x, data.target, l2=1.0)
    assert np.linalg.norm(penalized.w) < 0.5 * np.linalg.norm(plain.w)


def test_softmax_regression_on_digits():
    data = load_digits()
    train, test = split(len(data.target))
    x_train, x_test = standardize(data.data[train], data.data[test])
    model = SoftmaxRegression().fit(x_train, data.target[train])
    assert model.losses[0] == pytest.approx(np.log(10))      # uniform over 10 classes
    assert np.mean(model.predict(x_test) == data.target[test]) > 0.95
    assert np.allclose(model.predict_proba(x_test).sum(axis=1), 1.0)
    assert model.w.shape == (64, 10)                         # one weight vector per class


def test_softmax_with_two_classes_is_the_sigmoid():
    z = np.array([[0.7, -1.3]])
    assert softmax(z)[0, 0] == pytest.approx(float(sigmoid(np.array(0.7 - (-1.3)))))
