from aicourse.agent import Limits
from aicourse.shop import make_tasks
from agent_loop_solutions import compaction_effect, parallel_vs_sequential, tail_report


def test_parallel_calls_save_model_calls():
    tasks = [t for t in make_tasks() if t.kind == "priciest_item"]
    r = parallel_vs_sequential(tasks)
    assert r["parallel"][1] < r["one call per turn"][1]


def test_limits_cut_the_tail():
    tasks = [t for t in make_tasks() if t.kind in ("cancel_all", "priciest_item")]
    loose = tail_report(tasks, Limits(max_steps=50, max_repeats=0), seeds=range(2))
    tight = tail_report(tasks, Limits(max_steps=12, max_repeats=3), seeds=range(2))
    assert tight["max"] < loose["max"]


def test_naive_compaction_hurts():
    r = compaction_effect(make_tasks())
    full, stub = r.values()
    assert stub[0] < full[0] and stub[1] > full[1]
