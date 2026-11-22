import time
from typing import Literal

import pytest

from aicourse.tooluse import (ScriptedToolModel, Tool, ToolCall, execute, execute_all, run_tool_loop, tool,
                              validate_input)


@tool
def add(a: int, b: int) -> int:
    """Add two whole numbers and return the sum.

    Args:
        a: The first number.
        b: The second number.
    """
    return a + b


@tool(side_effects=True)
def delete_file(path: str, mode: Literal["soft", "hard"], note: str | None) -> str:
    """Delete a file. Only when the user asked."""
    return f"deleted {path}"


def test_schema_from_signature_and_docstring():
    assert add.description == "Add two whole numbers and return the sum."
    assert add.input_schema == {"type": "object", "additionalProperties": False, "required": ["a", "b"],
                                "properties": {"a": {"type": "integer", "description": "The first number."},
                                               "b": {"type": "integer", "description": "The second number."}}}
    props = delete_file.input_schema["properties"]
    assert props["mode"] == {"type": "string", "enum": ["soft", "hard"]}
    assert props["note"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert delete_file.side_effects and add.to_api()["strict"] is True and "strict" not in add.to_api(strict=False)


def test_a_tool_needs_a_docstring_and_describable_types():
    with pytest.raises(ValueError):
        tool(lambda x: x)
    with pytest.raises(TypeError):
        def f(x: set) -> str:
            """Something."""
        tool(f)


def test_validate_input():
    assert validate_input(add.input_schema, {"a": 1, "b": 2}) == []
    assert validate_input(add.input_schema, {"a": 1}) == ["missing argument 'b'"]
    assert validate_input(add.input_schema, {"a": 1, "b": True}) == ["argument 'b' has the wrong type or value: True"]
    assert "unexpected argument 'c'" in validate_input(add.input_schema, {"a": 1, "b": 2, "c": 3})
    assert validate_input(delete_file.input_schema, {"path": "x", "mode": "soft", "note": None}) == []
    assert validate_input(add.input_schema, ["a"]) == ["arguments must be a JSON object"]


def test_execute_turns_every_failure_into_an_error_result():
    tools = {"add": add, "delete_file": delete_file}
    assert execute(ToolCall("1", "add", {"a": 2, "b": 3}), tools) == {"type": "tool_result", "tool_use_id": "1",
                                                                     "content": "5"}
    for call, text in ((ToolCall("2", "nope", {}), "no tool named 'nope'"),
                       (ToolCall("3", "add", {"a": "x", "b": 1}), "wrong type")):
        result = execute(call, tools)
        assert result["is_error"] and text in result["content"]

    def boom() -> str:
        """Always fails, for testing."""
        raise RuntimeError("disk full")
    assert "RuntimeError: disk full" in execute(ToolCall("4", "boom", {}), {"boom": tool(boom)})["content"]
    declined = execute(ToolCall("5", "delete_file", {"path": "x", "mode": "hard", "note": None}), tools,
                       approve=lambda c: False)
    assert declined["is_error"] and "declined" in declined["content"]


def test_parallel_execution_keeps_order_and_saves_time():
    def slow(n: int) -> int:
        """Wait a little, then return the number."""
        time.sleep(0.1)
        return n
    tools = {"slow": tool(slow)}
    calls = [ToolCall(str(i), "slow", {"n": i}) for i in range(4)]
    start = time.perf_counter()
    results = execute_all(calls, tools, parallel=True)
    assert time.perf_counter() - start < 0.3
    assert [r["content"] for r in results] == ["0", "1", "2", "3"]


def test_loop_sends_all_results_in_one_message_and_finishes():
    model = ScriptedToolModel([[("add", {"a": 1, "b": 2}), ("add", {"a": 3, "b": 4})], "The sums are 3 and 7."])
    result = run_tool_loop(model, "system", "add things", [add])
    assert result.answer == "The sums are 3 and 7." and result.stopped == "answered"
    assert result.steps == 2 and result.tool_calls == 2
    assert [m["role"] for m in result.messages] == ["user", "assistant", "user", "assistant"]
    results = result.messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["call_1_0", "call_1_1"] and results[1]["content"] == "7"
    assert model.seen[1][-1]["content"][0]["type"] == "tool_result"


def test_loop_limits_and_stop_reasons():
    looping = ScriptedToolModel([[("add", {"a": 1, "b": 1})]] * 10)
    assert run_tool_loop(looping, "s", "u", [add], max_steps=3).stopped == "step_limit"

    class Refuses:
        def step(self, system, messages, tools):
            from aicourse.tooluse import Turn
            return Turn("", [], "refusal", [])
    assert run_tool_loop(Refuses(), "s", "u", [add]).stopped == "refusal"
    assert isinstance(add, Tool)
