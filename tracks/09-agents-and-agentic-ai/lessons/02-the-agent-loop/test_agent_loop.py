from aicourse.agent import Limits
from aicourse.shop import SYSTEM, Shop, ToolStyle, check, make_tasks, shop_tools
from aicourse.simagent import SimAgent
from aicourse.tooluse import ScriptedToolModel
from agent_loop import STOP_CONDITIONS, definition_tokens, minimal_loop, run_suite, token_growth


def test_minimal_loop_solves_a_task_and_returns_errors_as_results():
    tasks = make_tasks()
    task = next(t for t in tasks if t.kind == "latest_order")
    shop = Shop()
    answer, messages = minimal_loop(SimAgent(slip=0, arg_slip=0), SYSTEM, task.prompt, shop_tools(shop))
    assert check(task, answer, shop).success
    model = ScriptedToolModel([[("get_order", {"order_id": "nope"})], "done"])
    answer, messages = minimal_loop(model, SYSTEM, "x", shop_tools(Shop()))
    assert answer == "done" and messages[2]["content"][0]["is_error"]


def test_minimal_loop_gives_up_at_its_step_limit():
    model = ScriptedToolModel([[("get_order", {"order_id": "A1001"})]] * 5)
    answer, messages = minimal_loop(model, SYSTEM, "x", shop_tools(Shop()), max_steps=3)
    assert answer == "" and len(messages) == 7


def test_limits_cap_the_cost_of_looping_runs():
    tasks = [t for t in make_tasks() if t.kind in ("cancel_all", "priciest_item")]
    loose = run_suite(tasks, STOP_CONDITIONS["no real limit (50 steps)"], ToolStyle(errors="bare"), seeds=range(2), fix_bare=0.1)
    tight = run_suite(tasks, STOP_CONDITIONS["step limit 12 + repeat stop"], ToolStyle(errors="bare"), seeds=range(2), fix_bare=0.1)
    assert tight["max_tokens"] < loose["max_tokens"] and tight["total_tokens"] < loose["total_tokens"]
    assert loose["success"] >= tight["success"]


def test_tokens_grow_with_every_call():
    task = next(t for t in make_tasks() if t.kind == "priciest_item")
    growth = token_growth(task)
    assert growth == sorted(growth) and growth[0] > definition_tokens(shop_tools(Shop()))


def test_tight_truncation_breaks_list_tasks():
    tasks = [t for t in make_tasks() if t.kind == "total_spent"]
    wide = run_suite(tasks, Limits(max_result_chars=8000), ToolStyle(verbose=True), seeds=range(1))
    narrow = run_suite(tasks, Limits(max_result_chars=500), ToolStyle(verbose=True), seeds=range(1))
    assert narrow["success"] < wide["success"]
