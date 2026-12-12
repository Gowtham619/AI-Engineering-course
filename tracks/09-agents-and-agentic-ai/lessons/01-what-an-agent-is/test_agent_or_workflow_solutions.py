from aicourse.shop import make_tasks
from agent_or_workflow import compare, workflow
from agent_or_workflow_solutions import hybrid, max_steps_for, required_reliability, slip_sweep


def test_hybrid_beats_workflow_and_is_cheaper_than_the_agent():
    tasks = make_tasks()
    h, w = compare(tasks, hybrid), compare(tasks, workflow)
    assert h["all"] > w["all"] and h["tokens"] < 2000


def test_reliability_budgets():
    assert max_steps_for(0.99, 0.9) == 10 and max_steps_for(0.95, 0.9) == 2
    assert abs(required_reliability(20, 0.9) ** 20 - 0.9) < 1e-9


def test_more_slips_mean_less_success():
    tasks = [t for t in make_tasks() if t.kind == "priciest_item"]
    rows = slip_sweep(tasks, slips=(0.0, 0.3), seeds=range(2))
    assert rows[0][1] > rows[1][1]
