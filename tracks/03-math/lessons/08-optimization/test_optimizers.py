import numpy as np
import pytest

from optimizers import (Adam, GradientDescent, Momentum, bowl, bowl_gradient, minimize,
                        rosenbrock, rosenbrock_gradient, warmup_cosine)

START = np.array([10.0, 1.0])


def numerical_gradient(f, x, h=1e-6):
    return np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])


def test_hand_written_gradients_are_correct():
    for point in (np.array([1.5, -0.5]), np.array([-1.0, 2.0])):
        assert np.allclose(bowl_gradient(point), numerical_gradient(bowl, point), atol=1e-5)
        assert np.allclose(rosenbrock_gradient(point), numerical_gradient(rosenbrock, point), atol=1e-4)
    assert np.allclose(rosenbrock_gradient(np.array([1.0, 1.0])), 0)   # flat at the minimum


def test_gradient_descent_step():
    assert GradientDescent(0.1).step(np.array([1.0, 2.0]), np.array([10.0, -10.0])).tolist() == [0.0, 3.0]


def test_gradient_descent_converges_with_a_good_learning_rate():
    path = minimize(bowl_gradient, START, GradientDescent(0.07), 100)
    assert path.shape == (101, 2)
    assert bowl(path[-1]) < 1e-4
    values = [bowl(p) for p in path]
    assert all(later <= earlier for earlier, later in zip(values, values[1:]))


def test_learning_rate_too_small_is_slow_and_too_large_diverges():
    slow = minimize(bowl_gradient, START, GradientDescent(0.01), 100)
    assert bowl(slow[-1]) > 1.0                       # still far away after 100 steps
    # The steep direction has curvature 25, so steps above 2 / 25 = 0.08 overshoot more each time.
    assert bowl(minimize(bowl_gradient, START, GradientDescent(0.079), 100)[-1]) < 1.0
    assert bowl(minimize(bowl_gradient, START, GradientDescent(0.081), 100)[-1]) > 1000.0


def test_momentum_accumulates_velocity():
    optimizer = Momentum(learning_rate=0.1, beta=0.9)
    x = np.array([0.0])
    steps = []
    for _ in range(3):
        new = optimizer.step(x, np.array([1.0]))      # the same gradient every time
        steps.append(float(x[0] - new[0]))
        x = new
    assert steps == pytest.approx([0.1, 0.19, 0.271])  # each step is larger than the last


def test_adam_first_step_ignores_gradient_scale():
    step = Adam(0.1).step(np.array([5.0, -300.0]), np.array([0.001, 1000.0])) - np.array([5.0, -300.0])
    assert np.allclose(step, [-0.1, -0.1], atol=1e-5)   # a million-fold difference in gradient, same step


def test_momentum_and_adam_beat_plain_descent_in_a_narrow_valley():
    start = np.array([-1.0, 1.0])
    plain = rosenbrock(minimize(rosenbrock_gradient, start, GradientDescent(0.001), 2000)[-1])
    momentum = rosenbrock(minimize(rosenbrock_gradient, start, Momentum(0.0005), 2000)[-1])
    adam = rosenbrock(minimize(rosenbrock_gradient, start, Adam(0.02), 2000)[-1])
    assert plain > 0.01                     # still crawling along the valley floor
    assert momentum < 1e-3 and adam < 1e-6
    assert np.allclose(minimize(rosenbrock_gradient, start, Adam(0.02), 2000)[-1], [1, 1], atol=1e-3)


def test_warmup_cosine_schedule():
    rates = [warmup_cosine(step, total_steps=100, peak=1.0, warmup_steps=10) for step in range(100)]
    assert rates[0] == pytest.approx(0.1) and rates[9] == pytest.approx(1.0)
    assert rates[:10] == sorted(rates[:10])                    # rising during warm-up
    assert rates[10:] == sorted(rates[10:], reverse=True)      # falling afterwards
    assert rates[55] == pytest.approx(0.5)                     # half way down
    assert rates[-1] < 0.001
    assert warmup_cosine(99, 100, 1.0, 10, floor=0.1) > 0.1
