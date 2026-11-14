import pytest

from reasoning_and_vision_solutions import images_that_fit, simulate_vote, thinking_multiplier, votes_needed


def test_votes_needed():
    assert votes_needed(0.9, 0.9) == 1
    assert votes_needed(0.6, 0.648) == 3
    assert votes_needed(0.7, 0.99) > votes_needed(0.9, 0.99)
    assert votes_needed(0.4, 0.9) is None and votes_needed(0.5, 0.9) is None


def test_scattered_wrong_answers_let_a_minority_win():
    assert simulate_vote(0.4, 15, wrong_options=1) < 0.4
    assert simulate_vote(0.4, 15, wrong_options=20) > 0.9
    assert simulate_vote(1.0, 3, 5) == 1.0


def test_thinking_multiplier_and_image_budget():
    assert thinking_multiplier(1000, 0, 200) == 1.0
    assert thinking_multiplier(1000, 4000, 200) == pytest.approx(11.0)
    assert images_that_fit(200_000, 224, 224, reserve=0) == 200_000 // 256
    assert images_that_fit(200_000, 4032, 3024) == 196_000 // 9408
