"""An agent loop with stop conditions, budgets, guards and a recorded trajectory. Built in lesson 9.2.

    from aicourse.agent import Limits, run_agent

    trajectory = run_agent(model, system, "What is the status of order A1023?", tools,
                           limits=Limits(max_steps=10, max_tokens=50_000))
    trajectory.answer, trajectory.stopped, trajectory.model_calls, trajectory.tokens
    trajectory.save("runs.jsonl")

Lesson 6.4's run_tool_loop is the minimal loop. This one adds what production agents need:
- stop conditions: an answer, a step limit, a token budget, a wall-clock limit, and a repeated-call detector;
- tool results truncated to a size limit, with a note saying so;
- guards: deterministic checks that can veto a call before it runs (lesson 9.10), and an approval hook;
- a trajectory: every model call and tool call, with token estimates and timings, savable as JSON lines.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from aicourse.llm import estimate_tokens
from aicourse.tooluse import Tool, ToolCall, ToolModel, execute

Guard = Callable[[ToolCall], "str | None"]       # returns a reason to block the call, or None


@dataclass(frozen=True)
class Limits:
    max_steps: int = 12               # model calls
    max_tokens: int = 200_000         # input + output tokens across the run (estimated)
    max_seconds: float = 120.0
    max_repeats: int = 3              # the same call failing this many times in a row stops the run
    max_result_chars: int = 8_000     # longer tool results are cut, with a note


@dataclass
class Step:
    kind: str                         # "model" or "tool"
    name: str                         # the tool name, or "model"
    input: dict | str
    output: str
    error: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


@dataclass
class Trajectory:
    task: str
    steps: list[Step] = field(default_factory=list)
    answer: str = ""
    stopped: str = ""                 # answered, step_limit, token_limit, time_limit, repeated_call, max_tokens, refusal
    messages: list[dict] = field(default_factory=list)

    @property
    def model_calls(self) -> int:
        return sum(s.kind == "model" for s in self.steps)

    @property
    def tool_calls(self) -> int:
        return sum(s.kind == "tool" for s in self.steps)

    @property
    def tokens(self) -> int:
        return sum(s.input_tokens + s.output_tokens for s in self.steps)

    @property
    def calls(self) -> list[tuple[str, dict]]:
        return [(s.name, s.input) for s in self.steps if s.kind == "tool"]

    def to_dict(self) -> dict:
        return {"task": self.task, "answer": self.answer, "stopped": self.stopped, "model_calls": self.model_calls,
                "tool_calls": self.tool_calls, "tokens": self.tokens, "steps": [asdict(s) for s in self.steps]}

    def save(self, path: str | Path) -> None:
        with Path(path).open("a") as f:
            f.write(json.dumps(self.to_dict(), default=str) + "\n")


def count_tokens(system: str, messages: list[dict], tools: list[Tool]) -> int:
    """Estimated input tokens of one model call: the system prompt, every message and the tool definitions.
    This is what a provider bills for each call: the whole history, every time."""
    text = system + json.dumps(messages, default=str) + json.dumps([t.to_api() for t in tools])
    return estimate_tokens(text)


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[truncated: {len(text) - limit} more characters. Ask for less, or page through the results.]"


def run_agent(model: ToolModel, system: str, task: str, tools: list[Tool], limits: Limits = Limits(),
              guards: list[Guard] = (), approve: Callable[[ToolCall], bool] | None = None,
              wrap_results: bool = False) -> Trajectory:
    """Run one task to an answer or a limit, recording everything.

    wrap_results puts each tool result inside <tool_result> tags, so the model can tell data from instructions
    (one of the injection defences in lesson 9.10).
    """
    start = time.perf_counter()
    registry = {t.name: t for t in tools}
    trajectory = Trajectory(task)
    messages: list[dict] = [{"role": "user", "content": task}]
    trajectory.messages = messages
    failures: dict[str, int] = {}
    for _ in range(limits.max_steps):
        if trajectory.tokens >= limits.max_tokens:
            trajectory.stopped = "token_limit"
            return trajectory
        if time.perf_counter() - start > limits.max_seconds:
            trajectory.stopped = "time_limit"
            return trajectory
        tokens_in = count_tokens(system, messages, tools)
        t0 = time.perf_counter()
        turn = model.step(system, messages, tools)
        text_out = turn.text + json.dumps([[c.name, c.input] for c in turn.tool_calls])
        trajectory.steps.append(Step("model", "model", f"{len(messages)} messages", turn.text or f"{len(turn.tool_calls)} tool calls",
                                     input_tokens=tokens_in, output_tokens=estimate_tokens(text_out),
                                     seconds=time.perf_counter() - t0))
        messages.append({"role": "assistant", "content": turn.content})
        if turn.stop_reason in ("max_tokens", "refusal"):
            trajectory.answer, trajectory.stopped = turn.text, turn.stop_reason
            return trajectory
        if not turn.tool_calls:
            trajectory.answer, trajectory.stopped = turn.text, "answered"
            return trajectory
        results, signatures = [], {}
        for call in turn.tool_calls:
            t0 = time.perf_counter()
            reason = next((r for g in guards if (r := g(call))), None)
            if reason:
                result = {"type": "tool_result", "tool_use_id": call.id, "content": f"Blocked: {reason}", "is_error": True}
            else:
                result = execute(call, registry, approve)
            content = truncate(str(result["content"]), limits.max_result_chars)
            if wrap_results:
                content = f"<tool_result>\n{content}\n</tool_result>"
            result = {**result, "content": content}
            results.append(result)
            trajectory.steps.append(Step("tool", call.name, call.input, content, bool(result.get("is_error")),
                                         seconds=time.perf_counter() - t0))
            signature = json.dumps([call.name, call.input], sort_keys=True, default=str)
            signatures[signature] = signatures.get(signature, False) or not result.get("is_error")
        for signature, succeeded in signatures.items():          # count each failing call once per turn
            failures[signature] = 0 if succeeded else failures.get(signature, 0) + 1
        messages.append({"role": "user", "content": results})
        if limits.max_repeats and any(n >= limits.max_repeats for n in failures.values()):
            trajectory.stopped = "repeated_call"
            return trajectory
    trajectory.stopped = "step_limit"
    return trajectory
