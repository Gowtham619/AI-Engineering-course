from aicourse.shop import Shop, check, make_tasks
from agent_or_workflow import (agent, chained_success, compare, fit_step_reliability, single_call, success_by_steps,
                               workflow)


def test_single_call_only_answers_policy_questions():
    r = compare(make_tasks(), single_call)
    assert r["kinds"]["policy"] == 1.0 and r["kinds"]["order_status"] == 0.0 and r["model"] == 1.0


def test_workflow_is_perfect_on_known_kinds_and_escalates_the_rest():
    r = compare(make_tasks(), workflow)
    assert all(v == 1.0 for k, v in r["kinds"].items() if k != "priciest_item")
    assert r["kinds"]["priciest_item"] == 0.0 and r["model"] < 2.0


def test_agent_handles_every_kind_at_a_higher_cost():
    tasks = make_tasks()
    a, w = compare(tasks, agent), compare(tasks, workflow)
    assert a["kinds"]["priciest_item"] > 0.5 and a["model"] > w["model"] and a["tokens"] > 5 * w["tokens"]


def test_workflow_refund_follows_policy():
    for t in make_tasks():
        if t.kind == "refund":
            shop = Shop()
            assert check(t, workflow(t, shop).reply, shop).success


def test_reliability_fit_is_close_to_one_and_compounds():
    groups = success_by_steps(make_tasks(), seeds=range(2))
    p = fit_step_reliability(groups)
    assert 0.95 < p < 1.0
    assert chained_success(0.9, 2) == 0.81
