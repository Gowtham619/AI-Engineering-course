"""Tool use: let a model call your functions. Built in lesson 6.4; the agent tracks build on it.

    from aicourse.tooluse import tool, run_tool_loop, ScriptedToolModel

    @tool
    def lookup_order(order_id: str) -> dict:
        '''Look up an order by its ID.

        Args:
            order_id: The order number, like A1234.
        '''
        ...

    result = run_tool_loop(model, system, "Where is order A1234?", [lookup_order])

Messages use the Claude API's shapes, so the same loop drives a scripted model
in tests and a real model in production: assistant turns hold "text" and
"tool_use" blocks; tool results go back in a user turn as "tool_result" blocks.
"""
from __future__ import annotations

import inspect
import json
import re
import time
import types
import typing
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object", list: "array"}


# --- Defining tools --------------------------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    function: Callable[..., Any]
    side_effects: bool = False            # True for tools that change something: they may need approval

    def to_api(self, strict: bool = True) -> dict:
        """The tool definition as the Claude API expects it."""
        definition = {"name": self.name, "description": self.description, "input_schema": self.input_schema}
        if strict:
            definition["strict"] = True
        return definition


def _schema_for(annotation) -> dict:
    origin = typing.get_origin(annotation)
    if origin is Literal:
        values = list(typing.get_args(annotation))
        return {"type": JSON_TYPES[type(values[0])], "enum": values}
    if origin in (typing.Union, types.UnionType):
        options = [a for a in typing.get_args(annotation) if a is not type(None)]
        inner = _schema_for(options[0])
        return {"anyOf": [inner, {"type": "null"}]} if len(options) == 1 else {"anyOf": [_schema_for(o) for o in options]}
    if origin is list:
        (item,) = typing.get_args(annotation) or (str,)
        return {"type": "array", "items": _schema_for(item)}
    if annotation in JSON_TYPES:
        return {"type": JSON_TYPES[annotation]}
    raise TypeError(f"cannot describe {annotation!r} as JSON")


def _arg_docs(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into the description and the per-argument text."""
    summary, _, rest = doc.partition("Args:")
    args = {m.group(1): " ".join(m.group(2).split())
            for m in re.finditer(r"^\s+(\w+):\s*(.+?)(?=^\s+\w+:|\Z)", rest, re.M | re.S)}
    return " ".join(summary.split()), args


def tool(function: Callable | None = None, *, side_effects: bool = False):
    """Turn a typed, documented function into a Tool. The docstring is the description the model reads,
    so write it for the model: what the tool does, when to use it, what each argument means."""
    def wrap(fn: Callable) -> Tool:
        hints = typing.get_type_hints(fn)
        description, arg_docs = _arg_docs(inspect.getdoc(fn) or "")
        if not description:
            raise ValueError(f"{fn.__name__} needs a docstring: it is what the model reads")
        properties, required = {}, []
        for name, parameter in inspect.signature(fn).parameters.items():
            schema = _schema_for(hints[name])
            if name in arg_docs:
                schema["description"] = arg_docs[name]
            properties[name] = schema
            required.append(name)                           # strict mode: every property is required
        schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
        return Tool(fn.__name__, description, schema, fn, side_effects)
    return wrap(function) if function is not None else wrap


def validate_input(schema: dict, arguments: dict) -> list[str]:
    """A small JSON-schema check for tool arguments: required keys, no extras, types and enums."""
    if not isinstance(arguments, dict):
        return ["arguments must be a JSON object"]
    problems = [f"missing argument '{k}'" for k in schema["required"] if k not in arguments]
    problems += [f"unexpected argument '{k}'" for k in arguments if k not in schema["properties"]]
    for key, value in arguments.items():
        if key in schema["properties"] and not _matches(schema["properties"][key], value):
            problems.append(f"argument '{key}' has the wrong type or value: {value!r}")
    return problems


def _matches(schema: dict, value) -> bool:
    if "anyOf" in schema:
        return any(_matches(s, value) for s in schema["anyOf"])
    if "enum" in schema and value not in schema["enum"]:
        return False
    expected = schema.get("type")
    checks = {"string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
              "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
              "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
              "object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
              "null": lambda v: v is None}
    if expected == "array" and isinstance(value, list) and "items" in schema:
        return all(_matches(schema["items"], v) for v in value)
    return checks.get(expected, lambda v: True)(value)


# --- Running tools ---------------------------------------------------------------------------------------------------

@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


def execute(call: ToolCall, tools: dict[str, Tool], approve: Callable[[ToolCall], bool] | None = None) -> dict:
    """Run one call and return a tool_result block. Every failure becomes an error result the model
    can read and react to; nothing here raises."""
    def result(content: str, error: bool = False) -> dict:
        block = {"type": "tool_result", "tool_use_id": call.id, "content": content}
        return {**block, "is_error": True} if error else block

    chosen = tools.get(call.name)
    if chosen is None:
        return result(f"Error: there is no tool named '{call.name}'. Available: {', '.join(sorted(tools))}.", True)
    problems = validate_input(chosen.input_schema, call.input)
    if problems:
        return result("Error: " + "; ".join(problems) + ".", True)
    if chosen.side_effects and approve is not None and not approve(call):
        return result("The user declined this action. Do not retry it; explain what you would have done.", True)
    try:
        value = chosen.function(**call.input)
    except Exception as e:                                          # noqa: BLE001 - the model should see the failure
        return result(f"Error: {type(e).__name__}: {e}", True)
    return result(value if isinstance(value, str) else json.dumps(value, default=str))


def execute_all(calls: list[ToolCall], tools: dict[str, Tool], parallel: bool = True,
                approve: Callable[[ToolCall], bool] | None = None) -> list[dict]:
    """Run every call from one assistant turn. Results come back in the order of the calls,
    to be sent together in a single user message."""
    if not parallel or len(calls) < 2:
        return [execute(c, tools, approve) for c in calls]
    with ThreadPoolExecutor(max_workers=min(8, len(calls))) as pool:
        return list(pool.map(lambda c: execute(c, tools, approve), calls))


# --- The model side ---------------------------------------------------------------------------------------------------

@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str                      # "tool_use", "end_turn", "max_tokens", "refusal"
    content: list = field(default_factory=list)     # the assistant content to append to the history, unchanged


class ToolModel(Protocol):
    def step(self, system: str, messages: list[dict], tools: list[Tool]) -> Turn: ...


def assistant_content(text: str, calls: list[ToolCall]) -> list[dict]:
    blocks = [{"type": "text", "text": text}] if text else []
    return blocks + [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]


class ScriptedToolModel:
    """Replays a fixed list of turns, for tests and lessons. Each scripted turn is either a string
    (a final answer) or a list of (tool name, arguments) pairs (tool calls). It records what it was sent."""

    def __init__(self, script: list[str | list[tuple[str, dict]]]) -> None:
        self.script = list(script)
        self.seen: list[list[dict]] = []

    def step(self, system: str, messages: list[dict], tools: list[Tool]) -> Turn:
        self.seen.append(json.loads(json.dumps(messages, default=str)))
        if not self.script:
            return Turn("(script exhausted)", [], "end_turn", assistant_content("(script exhausted)", []))
        item = self.script.pop(0)
        if isinstance(item, str):
            return Turn(item, [], "end_turn", assistant_content(item, []))
        calls = [ToolCall(f"call_{len(self.seen)}_{i}", name, args) for i, (name, args) in enumerate(item)]
        return Turn("", calls, "tool_use", assistant_content("", calls))


class ClaudeToolModel:
    """The Claude API as a ToolModel. Needs `uv sync --extra claude` and credentials; costs money."""

    def __init__(self, model: str = "claude-opus-5-5", max_tokens: int = 16000) -> None:
        import anthropic

        self.client, self.model, self.max_tokens = anthropic.Anthropic(), model, max_tokens

    def step(self, system: str, messages: list[dict], tools: list[Tool]) -> Turn:
        response = self.client.beta.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
            tools=[t.to_api() for t in tools], betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"]
        return Turn(text, calls, response.stop_reason, list(response.content))     # content passed back unchanged


# --- The loop ------------------------------------------------------------------------------------------------------------

@dataclass
class LoopResult:
    answer: str
    messages: list[dict]
    steps: int
    tool_calls: int
    stopped: str                           # "answered", "step_limit", "max_tokens", "refusal"
    seconds: float = 0.0


def run_tool_loop(model: ToolModel, system: str, user: str, tools: list[Tool], max_steps: int = 8,
                  parallel: bool = True, approve: Callable[[ToolCall], bool] | None = None) -> LoopResult:
    """Call the model; run any tools it asks for; send the results back; repeat until it answers.

    Guard rails: a step limit (models can loop), errors returned as results (never raised),
    optional approval for tools with side effects, and the stop reason checked every turn.
    """
    start = time.perf_counter()
    registry = {t.name: t for t in tools}
    messages: list[dict] = [{"role": "user", "content": user}]
    calls_made = 0
    for step in range(1, max_steps + 1):
        turn = model.step(system, messages, tools)
        messages.append({"role": "assistant", "content": turn.content})
        if turn.stop_reason in ("max_tokens", "refusal"):
            return LoopResult(turn.text, messages, step, calls_made, turn.stop_reason, time.perf_counter() - start)
        if not turn.tool_calls:
            return LoopResult(turn.text, messages, step, calls_made, "answered", time.perf_counter() - start)
        results = execute_all(turn.tool_calls, registry, parallel, approve)
        calls_made += len(results)
        messages.append({"role": "user", "content": results})            # all results in one message
    return LoopResult("", messages, max_steps, calls_made, "step_limit", time.perf_counter() - start)
