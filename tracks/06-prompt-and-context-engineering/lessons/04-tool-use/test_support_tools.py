import pytest

import support_tools
from aicourse.tooluse import run_tool_loop
from support_tools import TOOLS, LoopingModel, SupportPolicy, lint_tool, make_orders


@pytest.fixture(autouse=True)
def fresh_orders(monkeypatch):
    monkeypatch.setattr(support_tools, "ORDERS", make_orders())
    monkeypatch.setattr(support_tools, "REFUND_LOG", [])
    monkeypatch.setattr(support_tools, "LATENCY", 0.0)


def ask(question, **kwargs):
    return run_tool_loop(SupportPolicy(), "system", question, TOOLS, **kwargs)


def test_orders_are_reproducible():
    assert list(make_orders()) == list(make_orders()) and len(make_orders(10)) == 10


def test_lookup_of_two_orders_happens_in_one_turn():
    a, b = list(support_tools.ORDERS)[:2]
    result = ask(f"Where are {a} and {b}?")
    assert result.stopped == "answered" and result.steps == 2 and result.tool_calls == 2
    assert a in result.answer and b in result.answer and support_tools.ORDERS[a].status in result.answer


def test_parallel_tools_are_faster(monkeypatch):
    monkeypatch.setattr(support_tools, "LATENCY", 0.1)
    a, b = list(support_tools.ORDERS)[:2]
    question = f"Where are {a} and {b}, and what is the returns policy?"
    slow, fast = ask(question, parallel=False), ask(question, parallel=True)
    assert slow.seconds > 0.28 and fast.seconds < 0.2 and slow.answer == fast.answer


def test_errors_reach_the_model_and_its_answer():
    result = ask("Where is my order A0000?")
    assert "could not" in result.answer and "A0000" in result.answer and result.stopped == "answered"


def test_step_limit():
    assert run_tool_loop(LoopingModel(), "s", "hi", TOOLS, max_steps=4).steps == 4


def test_refund_needs_approval_and_happens_once():
    target = list(support_tools.ORDERS)[2]
    question = f"My order {target} is late, I want a refund."
    assert "declined" in ask(question, approve=lambda c: False).answer and support_tools.REFUND_LOG == []
    first = ask(question, approve=lambda c: True)
    second = ask(question, approve=lambda c: True)
    assert support_tools.REFUND_LOG == [target]
    assert '"amount": 0.0' in second.answer and "already refunded" in second.answer and first.tool_calls == 2


def test_refund_tool_is_not_offered_unless_asked():
    target = list(support_tools.ORDERS)[3]
    assert ask(f"Where is {target}?", approve=lambda c: True).tool_calls == 1 and support_tools.REFUND_LOG == []


def test_lint_tool():
    assert all(lint_tool(t) == [] for t in TOOLS)
    from aicourse.tooluse import tool

    @tool(side_effects=True)
    def wipe(x: str) -> str:
        """Wipes things."""
        return x
    problems = lint_tool(wipe)
    assert len(problems) == 4 and any("does not say when not to use it" in p for p in problems)
