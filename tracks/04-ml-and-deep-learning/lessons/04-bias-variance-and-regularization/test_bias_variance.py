import numpy as np
import pytest

from bias_variance import (NOISE, bias_variance, dropout, early_stopping_step, features, fit,
                           learning_curve, make_data, mse, predict, true_function, typical_errors)


def test_features_and_exact_fit():
    x = np.array([-1.0, 0.0, 0.5, 1.0])
    assert features(x, 2).tolist() == [[1, -1, 1], [1, 0, 0], [1, 0.5, 0.25], [1, 1, 1]]
    y = 3 - 2 * x + 0.5 * x ** 2
    assert np.allclose(fit(x, y, 2), [3.0, -2.0, 0.5])
    assert np.allclose(predict(fit(x, y, 2), x), y)


def test_training_error_always_falls_with_flexibility():
    errors = [typical_errors(degree)[0] for degree in (1, 3, 5, 9, 12)]
    assert errors == sorted(errors, reverse=True)


def test_validation_error_is_u_shaped():
    val = {degree: typical_errors(degree)[1] for degree in (1, 3, 9, 12)}
    assert val[1] > 2 * val[3]              # too simple: underfitting
    assert val[9] > val[3]                  # too flexible: overfitting
    assert val[12] > 5 * val[3]
    assert val[3] == pytest.approx(NOISE ** 2, abs=0.03)    # the best model is close to the noise floor


def test_the_gap_between_training_and_validation_error_signals_overfitting():
    simple_train, simple_val = typical_errors(1)
    flexible_train, flexible_val = typical_errors(12)
    assert simple_val - simple_train < 0.06            # both high, close together: underfitting
    assert flexible_val - flexible_train > 0.5         # low and high, far apart: overfitting


def test_simple_models_have_high_bias_and_flexible_ones_high_variance():
    bias_1, variance_1 = bias_variance(1)
    bias_3, variance_3 = bias_variance(3)
    bias_9, variance_9 = bias_variance(9)
    assert bias_1 > 20 * bias_3                 # a straight line cannot follow a sine curve
    assert variance_9 > 100 * variance_3        # a degree-9 fit swings wildly between datasets
    assert bias_9 < 0.05


def test_error_decomposes_into_bias_variance_and_noise():
    bias_squared, variance = bias_variance(3)
    errors = []
    for seed in range(300):
        rng = np.random.default_rng(seed)
        coefficients = fit(*make_data(30, rng), 3)
        x_val, y_val = make_data(2000, rng)
        errors.append(mse(y_val, predict(coefficients, x_val)))
    assert np.mean(errors) == pytest.approx(bias_squared + variance + NOISE ** 2, abs=0.015)


def test_l2_penalty_trades_variance_for_bias():
    unpenalized = typical_errors(12, 0.0)[1]
    moderate = typical_errors(12, 0.01)[1]
    heavy = typical_errors(12, 10.0)[1]
    assert moderate < 0.2 * unpenalized           # a small penalty rescues the flexible model
    assert heavy > 2 * moderate                   # too much penalty underfits

    bias_light, variance_light = bias_variance(12, 0.01)
    bias_heavy, variance_heavy = bias_variance(12, 10.0)
    assert bias_heavy > 10 * bias_light and variance_heavy < variance_light


def test_penalty_shrinks_coefficients_but_not_the_constant():
    rng = np.random.default_rng(0)
    x, y = make_data(30, rng)
    y = y + 5.0                                    # shift the data up
    plain, penalized = fit(x, y, 9), fit(x, y, 9, l2=1.0)
    assert np.linalg.norm(penalized[1:]) < 0.1 * np.linalg.norm(plain[1:])
    assert penalized[0] == pytest.approx(5.0, abs=0.3)   # the constant is left free to fit the offset


def test_more_data_cures_overfitting_but_not_underfitting():
    flexible = dict((n, val) for n, _, val in learning_curve(9, [15, 1000]))
    simple = dict((n, val) for n, _, val in learning_curve(1, [15, 1000]))
    assert flexible[15] > 10 * flexible[1000]
    assert flexible[1000] == pytest.approx(NOISE ** 2, abs=0.01)   # reaches the noise floor
    assert simple[1000] > 0.25                                     # stays bad however much data it gets


def test_early_stopping_step():
    assert early_stopping_step([5, 4, 3, 3.5, 3.2, 3.4, 3.6, 1.0], patience=3) == 2   # stops before seeing 1.0
    assert early_stopping_step([5, 4, 3, 3.5, 3.2, 2.9, 3, 3.1, 3.2, 3.3], patience=3) == 5
    assert early_stopping_step([3, 2, 1], patience=2) == 2


def test_dropout():
    rng = np.random.default_rng(0)
    x = np.ones((1000, 50))
    dropped = dropout(x, 0.4, rng)
    assert (dropped == 0).mean() == pytest.approx(0.4, abs=0.01)
    assert set(np.unique(dropped).round(6)) == {0.0, round(1 / 0.6, 6)}     # survivors are scaled up
    assert dropped.mean() == pytest.approx(1.0, abs=0.01)                   # so the average is unchanged
    assert dropout(x, 0.4, rng, training=False) is x                        # nothing happens at inference
    assert np.array_equal(true_function(np.array([0.0, 0.5])), [0.0, 1.0])
