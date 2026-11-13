import numpy as np
import pytest

from bias_variance import fit, make_data, mse, predict
from bias_variance_solutions import (augment_with_noise, diagnose, ensemble_variance, select_l2,
                                     soft_threshold)


def test_diagnose():
    assert diagnose(train_error=0.27, val_error=0.30, target_error=0.09) == "underfitting"
    assert diagnose(train_error=0.05, val_error=0.75, target_error=0.09) == "overfitting"
    assert diagnose(train_error=0.08, val_error=0.11, target_error=0.09) == "good fit"
    assert diagnose(train_error=0.001, val_error=0.05, target_error=0.05) == "good fit"   # meets the target


def test_select_l2_avoids_both_extremes():
    rng = np.random.default_rng(1)
    x, y = make_data(40, rng)
    chosen = select_l2(x, y, degree=12, candidates=[0.0, 1e-3, 1e-2, 1e-1, 10.0, 1000.0])
    assert chosen in (1e-3, 1e-2, 1e-1)
    x_val, y_val = make_data(2000, rng)
    error = lambda l2: mse(y_val, predict(fit(x, y, 12, l2), x_val))
    assert error(chosen) < error(0.0) and error(chosen) < error(1000.0)


def test_soft_threshold_produces_exact_zeros():
    w = np.array([3.0, -0.2, 0.05, -2.0])
    assert np.allclose(soft_threshold(w, 0.5), [2.5, 0.0, 0.0, -1.5])


def test_ensemble_variance():
    assert ensemble_variance(1.0, 1, 0.0) == 1.0
    assert ensemble_variance(1.0, 100, 0.0) == pytest.approx(0.01)     # independent: falls as 1/n
    assert ensemble_variance(1.0, 100, 1.0) == 1.0                     # identical models: no gain
    assert ensemble_variance(1.0, 100, 0.3) == pytest.approx(0.307)    # a floor set by the correlation


def test_augmentation_reduces_validation_error_of_a_flexible_model():
    rng = np.random.default_rng(0)
    errors_plain, errors_augmented = [], []
    for _ in range(40):
        x, y = make_data(30, rng)
        x_val, y_val = make_data(1000, rng)
        big_x, big_y = augment_with_noise(x, y, copies=20, scale=0.05)
        assert big_x.shape == (630,) and big_y.shape == (630,)
        errors_plain.append(mse(y_val, predict(fit(x, y, 12), x_val)))
        errors_augmented.append(mse(y_val, predict(fit(big_x, big_y, 12), x_val)))
    assert np.median(errors_augmented) < np.median(errors_plain)
