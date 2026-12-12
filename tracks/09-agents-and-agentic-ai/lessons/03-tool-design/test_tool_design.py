from aicourse.shop import Shop, ToolStyle, make_tasks, shop_tools
from tool_design import PROBES, definition_tokens, distractors, evaluate, opaque, review_toolset, with_task_shaped


def test_vague_tools_cost_calls_and_can_trigger_side_effects():
    tasks = make_tasks()
    clear = evaluate(tasks, lambda s: shop_tools(s), seeds=range(1))
    vague = evaluate(tasks, lambda s: shop_tools(s, ToolStyle(descriptions="vague")), seeds=range(1))
    hidden = evaluate(tasks, lambda s: opaque(shop_tools(s)), seeds=range(1))
    assert vague["tools"] > 1.3 * clear["tools"] and hidden["tools"] > 1.3 * clear["tools"]
    assert clear["violations"] == 0 and vague["violations"] + hidden["violations"] >= 1


def test_helpful_errors_prevent_loops():
    tasks = make_tasks()
    helpful = evaluate(tasks, lambda s: shop_tools(s), seeds=range(2))
    bare = evaluate(tasks, lambda s: shop_tools(s, ToolStyle(errors="bare")), seeds=range(2))
    assert helpful["success"] > bare["success"] and bare["stops"]["repeated_call"] > 0


def test_task_shaped_tool_saves_calls():
    named = [t for t in make_tasks() if t.kind in ("latest_order", "total_spent")]
    fine = evaluate(named, lambda s: shop_tools(s), seeds=range(1))
    shaped = evaluate(named, lambda s: with_task_shaped(s, shop_tools(s)), seeds=range(1))
    assert shaped["tools"] < fine["tools"] and shaped["success"] >= fine["success"]


def test_more_tools_cost_tokens():
    assert definition_tokens(shop_tools(Shop()) + distractors(56)) > 5 * definition_tokens(shop_tools(Shop()))
    assert len(distractors(56)) == 56 and len({t.name for t in distractors(56)}) == 56


def test_review_finds_real_problems():
    assert len(review_toolset(shop_tools(Shop()), PROBES)) < len(review_toolset(shop_tools(Shop(), ToolStyle(descriptions="vague")), PROBES))
    bare = review_toolset(shop_tools(Shop(), ToolStyle(errors="bare")), PROBES)
    assert any("does not say what a valid value looks like" in p for p in bare)
    assert any("overlap" in p for p in review_toolset(distractors(24)))
