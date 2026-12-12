from aicourse.shop import Shop, make_tasks, shop_tools
from tool_design import PROBES, distractors, review_toolset
from tool_design_solutions import ALL_PROBES, fixed_tools, retrieval_recall


def test_fixed_toolset_passes_review():
    assert review_toolset(fixed_tools(Shop()), PROBES) == []


def test_naive_tool_retrieval_misses_intermediate_tools():
    tasks = make_tasks()
    assert retrieval_recall(tasks, shop_tools(Shop()) + distractors(56), 8) < 0.8


def test_error_audit_passes_for_helpful_errors():
    assert not [p for p in review_toolset(shop_tools(Shop()), ALL_PROBES) if "error" in p or "accepted" in p]
