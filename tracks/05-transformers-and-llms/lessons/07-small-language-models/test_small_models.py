import pytest

from small_models import (api_cost, break_even_requests, cascade, cheapest_threshold, kv_cache_gb, make_questions,
                          memory_gb, self_hosted_cost, tokens_per_second, weights_gb)


def test_weights_memory_by_precision():
    assert weights_gb(8e9, 16) == pytest.approx(16.0)
    assert weights_gb(8e9, 4) == pytest.approx(4.0)
    assert weights_gb(8e9, 32) == 2 * weights_gb(8e9, 16)


def test_kv_cache_grows_with_context_and_shrinks_with_shared_heads():
    full = kv_cache_gb(n_layer=32, d_model=4096, context=8192)
    assert full == pytest.approx(2 * 32 * 8192 * 4096 * 2 / 1e9)             # about 4.3 GB
    assert kv_cache_gb(32, 4096, 16384) == pytest.approx(2 * full)
    assert kv_cache_gb(32, 4096, 8192, kv_ratio=0.25) == pytest.approx(full / 4)
    assert memory_gb(8e9, 4, 32, 4096, 8192, overhead=1.0) == pytest.approx(4.0 + full)


def test_speed_ceiling_is_bandwidth_over_size():
    assert tokens_per_second(8e9, 4, memory_bandwidth_gb_s=100) == pytest.approx(25.0)
    assert tokens_per_second(8e9, 16, 100) == pytest.approx(6.25)            # four times the bytes, a quarter the speed


def test_costs_and_break_even():
    assert api_cost(1000, 2000, 300, 3.0, 15.0) == pytest.approx(1000 * (0.006 + 0.0045))
    assert self_hosted_cost(730, 1.2) == pytest.approx(876.0)
    requests = break_even_requests(2000, 300, 3.0, 15.0, dollars_per_hour=1.2)
    assert api_cost(requests, 2000, 300, 3.0, 15.0) == pytest.approx(self_hosted_cost(730, 1.2))


CONFIDENCE = [0.9, 0.8, 0.6, 0.3]
SMALL = [True, True, False, False]
LARGE = [True, True, True, False]


def test_cascade_extremes():
    never = cascade(CONFIDENCE, SMALL, LARGE, threshold=0.0, small_cost=0.1)
    assert (never.accuracy, never.escalated, never.cost) == (0.5, 0.0, pytest.approx(0.1))
    always = cascade(CONFIDENCE, SMALL, LARGE, threshold=1.01, small_cost=0.1)
    assert (always.accuracy, always.escalated, always.cost) == (0.75, 1.0, pytest.approx(1.1))


def test_cascade_in_between_gets_large_model_accuracy_for_less():
    middle = cascade(CONFIDENCE, SMALL, LARGE, threshold=0.7, small_cost=0.1)
    assert middle.accuracy == 0.75 and middle.escalated == 0.5 and middle.cost == pytest.approx(0.6)


def test_cheapest_threshold():
    best = cheapest_threshold(CONFIDENCE, SMALL, LARGE, target_accuracy=0.75, small_cost=0.1)
    assert best.accuracy == 0.75 and best.cost == pytest.approx(0.6) and best.threshold == 0.8
    assert cheapest_threshold(CONFIDENCE, SMALL, LARGE, 0.5, 0.1).cost == pytest.approx(0.1)
    assert cheapest_threshold(CONFIDENCE, SMALL, LARGE, 0.9, 0.1) is None    # even the large model is not that good


def test_make_questions():
    story = "once there was a fox named mia who lived in a town. one day she found a red ball. mia was happy. " \
            "she felt proud and picked up the ball."
    questions = make_questions([story])
    assert ("name", "once there was a fox named mia who lived in a town. one day she found a red ball.", "mia") in questions
    assert [k for k, _, _ in questions] == ["name", "object"]
    assert questions[1][1].endswith("picked up the") and questions[1][2] == "ball"
    assert make_questions(["mia the cat lived in a town. she was happy."]) == []


def test_the_experiment_runs_end_to_end():
    pytest.importorskip("torch")
    from small_models import run_experiment

    r = run_experiment(small_steps=60, large_steps=60, n_stories=300)
    n = len(r["kind"])
    assert n > 20 and set(r["kind"]) == {"name", "object"}
    assert len(r["small_confidence"]) == len(r["small_correct"]) == len(r["large_correct"]) == n
    assert all(1 / 8 - 1e-6 <= c <= 1 for c in r["small_confidence"])       # the top of 8 options is at least 1/8
    assert 0 < r["small_cost"] < 0.2
