import json

from aicourse.agent import Limits, run_agent, truncate
from aicourse.shop import (KINDS, SYSTEM, Shop, ToolStyle, calculate, check, make_tasks, parse_result, refund_eligible,
                           shop_tools)
from aicourse.simagent import SimAgent, classify
from aicourse.tooluse import ScriptedToolModel


def test_tasks_cover_every_kind_and_are_reproducible():
    tasks = make_tasks()
    assert {t.kind for t in tasks} == set(KINDS)
    assert [t.prompt for t in tasks] == [t.prompt for t in make_tasks()]
    assert all(classify(t.prompt)[0] == t.kind for t in tasks)


def test_gold_trajectories_solve_every_task():
    """Replaying each task's gold calls on a fresh shop, then answering, must pass the checker."""
    for t in make_tasks():
        shop = Shop()
        tools = {x.name: x for x in shop_tools(shop)}
        for name, args in t.gold_calls:
            tools[name].function(**args)
        reply = " ".join(t.answers[0]) + " (" + ", ".join(t.cancelled) + ")"
        assert check(t, reply, shop).success, t.id


def test_checker_catches_policy_breaks_and_wrong_amounts():
    t = next(t for t in make_tasks() if t.kind == "refund" and not t.data["eligible"])
    shop = Shop()
    shop.issue_refund(t.data["order_id"], 1.0, "x")
    outcome = check(t, "It cannot be refunded.", shop)
    assert not outcome.success and "breaks the refund policy" in outcome.violations[0]


def test_tools_return_helpful_or_bare_errors():
    shop = Shop()
    helpful = {t.name: t for t in shop_tools(shop)}["get_order"]
    bare = {t.name: t for t in shop_tools(shop, ToolStyle(errors="bare"))}["get_order"]
    for tool, expected in ((helpful, "look like"), (bare, "Invalid request")):
        try:
            tool.function(order_id="#A1001")
        except ValueError as e:
            assert expected in str(e)


def test_policy_and_calculator():
    o = next(iter(Shop().orders.values()))
    assert refund_eligible(o) in (True, False)
    assert calculate("149 + 29.5") == 178.5


def test_sim_agent_solves_most_tasks_and_is_repeatable():
    tasks = make_tasks()

    def run(seed):
        ok = []
        for t in tasks:
            shop = Shop()
            tr = run_agent(SimAgent(seed=seed), SYSTEM, t.prompt, shop_tools(shop))
            ok.append(check(t, tr.answer, shop).success)
        return ok

    first = run(0)
    assert sum(first) / len(first) > 0.9 and first == run(0)


def test_run_agent_stops_on_repeated_failures_and_records_steps(tmp_path):
    model = ScriptedToolModel([[("get_order", {"order_id": "bad"})]] * 6)
    shop = Shop()
    tr = run_agent(model, SYSTEM, "x", shop_tools(shop), Limits(max_repeats=3))
    assert tr.stopped == "repeated_call" and tr.tool_calls == 3 and tr.model_calls == 3
    tr.save(tmp_path / "runs.jsonl")
    assert json.loads((tmp_path / "runs.jsonl").read_text())["stopped"] == "repeated_call"


def test_truncation_keeps_complete_records_readable():
    text = json.dumps([{"id": i, "status": "x"} for i in range(50)])
    cut = truncate(text, 100)
    assert "truncated" in cut and 1 <= len(parse_result(cut)) < 50
