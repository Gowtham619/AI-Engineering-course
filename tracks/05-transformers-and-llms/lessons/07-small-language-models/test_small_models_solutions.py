import pytest

from small_models_solutions import calibration, largest_model, router, split_evaluation


def test_largest_model():
    assert largest_model(8) == pytest.approx(10e9)                 # (8 x 0.75 - 1) GB at half a byte each
    assert largest_model(8, bits=16) == pytest.approx(2.5e9)
    assert largest_model(1) == 0.0


def test_router_pays_for_one_model_per_request():
    result = router([False, False, True, True], [True, True, False, False], [True, True, True, False], small_cost=0.1)
    assert result.accuracy == 0.75 and result.escalated == 0.5
    assert result.cost == pytest.approx(0.5 * 1.0 + 0.5 * 0.1)     # cheaper than the cascade's 0.6 at the same split


def test_calibration_bands():
    rows = calibration([0.95, 0.92, 0.6, 0.55, 0.2], [True, True, True, False, False])
    assert [(low, count) for low, _, count, _, _ in rows] == [(0.0, 1), (0.5, 2), (0.9, 2)]
    assert rows[-1][4] == 1.0 and rows[1][4] == 0.5 and rows[0][4] == 0.0
    assert rows[1][3] == pytest.approx(0.575)


def test_split_evaluation_uses_separate_halves():
    r = {"small_confidence": [0.9, 0.9, 0.2, 0.2] * 5, "small_correct": [True, True, False, False] * 5,
         "large_correct": [True] * 20, "small_cost": 0.1}
    chosen, tested = split_evaluation(r, target=1.0)
    assert chosen.accuracy == 1.0 and tested.accuracy == 1.0
    assert 0.2 < chosen.threshold <= 0.9 and tested.escalated == 0.5
