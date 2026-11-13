import numpy as np
import pytest

from optimizers import Adam, bowl, bowl_gradient, minimize
from optimizers_solutions import AdamW, RMSProp, clip_by_norm, sgd_linear_regression


def test_rmsprop_equalizes_step_sizes_and_converges():
    step = RMSProp(0.1).step(np.zeros(2), np.array([0.001, 1000.0]))
    assert step[0] == pytest.approx(step[1], rel=1e-3)        # same step despite very different gradients
    path = minimize(bowl_gradient, np.array([10.0, 1.0]), RMSProp(0.1), 300)
    assert bowl(path[-1]) < 0.05


def test_adamw_shrinks_weights_that_get_no_gradient():
    x = np.array([10.0, -4.0])
    zero_gradient = np.zeros(2)
    assert np.allclose(Adam(0.1).step(x, zero_gradient), x)                # plain Adam leaves them alone
    decayed = AdamW(0.1, weight_decay=0.5).step(x, zero_gradient)
    assert np.allclose(decayed, x * (1 - 0.1 * 0.5))


def test_clip_by_norm():
    assert clip_by_norm(np.array([3.0, 4.0]), 10.0).tolist() == [3.0, 4.0]      # short enough: untouched
    clipped = clip_by_norm(np.array([30.0, 40.0]), 5.0)
    assert np.linalg.norm(clipped) == pytest.approx(5.0)
    assert np.allclose(clipped, [3.0, 4.0])                                      # same direction


def test_sgd_recovers_the_true_weights():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 3))
    true_w = np.array([2.0, -1.0, 0.5])
    y = x @ true_w + 0.01 * rng.normal(size=400)
    w = sgd_linear_regression(x, y, learning_rate=0.05, epochs=30, batch_size=16)
    assert np.allclose(w, true_w, atol=0.02)
