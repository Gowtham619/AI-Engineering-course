"""Lesson 9.2: the agent loop from scratch, then the stop conditions and budgets it needs.

    uv run python tracks/09-agents-and-agentic-ai/lessons/02-the-agent-loop/agent_loop.py

`minimal_loop` is the whole idea in plain Python. aicourse.agent.run_agent is the same loop with stop
conditions, budgets, truncation, guards and a recorded trajectory. The shop and its tools are real; the
model is SimAgent (rules, not a language model), so treat the numbers as the shape of each effect.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from aicourse.agent import Limits, Trajectory, count_tokens, run_agent
from aicourse.shop import SYSTEM, Shop, Task, ToolStyle, check, make_tasks, shop_tools
from aicourse.simagent import SimAgent
from aicourse.tooluse import Tool


# --- The loop, from scratch -----------------------------------------------------------------------------------------

def minimal_loop(model, system: str, task: str, tools: list[Tool], max_steps: int = 10) -> tuple[str, list[dict]]:
    """Ask the model; run the tools it asks for; send back the results; repeat until it answers."""
    by_name = {t.name: t for t in tools}
    messages = [{"role": "user", "content": task}]
    for _ in range(max_steps):
        turn = model.step(system, messages, tools)                  # 1. the model decides
        messages.append({"role": "assistant", "content": turn.content})
        if not turn.tool_calls:                                     # 2. no tool call: it has answered
            return turn.text, messages
        results = []
        for call in turn.tool_calls:                                # 3. act: run every requested tool
            try:
                output = json.dumps(by_name[call.name].function(**call.input))
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": output})
            except Exception as e:                                  # errors go back to the model, never up
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": f"Error: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})       # 4. observe: all results in one message
    return "", messages


# --- Experiments ----------------------------------------------------------------------------------------------------

def run_suite(tasks: list[Task], limits: Limits, style: ToolStyle = ToolStyle(), seeds=range(3), **behaviour) -> dict:
    ok, runs = [], []
    for seed in seeds:
        for task in tasks:
            shop = Shop()
            t = run_agent(SimAgent(seed=seed, **behaviour), SYSTEM, task.prompt, shop_tools(shop, style), limits)
            ok.append(check(task, t.answer, shop).success)
            runs.append(t)
    tokens = [t.tokens for t in runs]
    return {"success": sum(ok) / len(ok), "model": statistics.mean(t.model_calls for t in runs),
            "tokens": statistics.mean(tokens), "max_tokens": max(tokens), "total_tokens": sum(tokens),
            "stops": Counter(t.stopped for t in runs)}


STOP_CONDITIONS = {
    "no real limit (50 steps)": Limits(max_steps=50, max_repeats=0),
    "step limit 12": Limits(max_steps=12, max_repeats=0),
    "step limit 12 + repeat stop": Limits(max_steps=12, max_repeats=3),
    "+ token budget 6k": Limits(max_steps=12, max_repeats=3, max_tokens=6000),
}


def token_growth(task: Task, seed: int = 0) -> list[int]:
    """Input tokens of each model call in one run: the whole history is sent every time."""
    shop = Shop()
    t = run_agent(SimAgent(seed=seed), SYSTEM, task.prompt, shop_tools(shop))
    return [s.input_tokens for s in t.steps if s.kind == "model"]


def definition_tokens(tools: list[Tool]) -> int:
    return count_tokens("", [], tools)


def main() -> None:
    tasks = make_tasks()
    shop = Shop()
    task = next(t for t in tasks if t.kind == "total_spent" and t.data["total"] > 0)
    answer, messages = minimal_loop(SimAgent(), SYSTEM, task.prompt, shop_tools(shop))
    print(f"minimal loop: {task.prompt!r}\n  -> {answer}  ({len(messages)} messages, success {check(task, answer, shop).success})\n")

    print("stop conditions, with tools that return bare errors ('Invalid request.') and an agent that rarely fixes them:")
    print(f"  {'loop':<30}{'success':>8}{'model':>7}{'tokens':>8}{'max':>8}{'total':>9}  stops")
    for name, limits in STOP_CONDITIONS.items():
        r = run_suite(tasks, limits, ToolStyle(errors="bare"), fix_bare=0.1)
        print(f"  {name:<30}{r['success']:>8.3f}{r['model']:>7.2f}{r['tokens']:>8.0f}{r['max_tokens']:>8}{r['total_tokens']:>9}  {dict(r['stops'])}")

    print("\ninput tokens per model call (one priciest_item task): the history is resent every time")
    big = max((t for t in tasks if t.kind == "priciest_item"), key=lambda t: t.steps)
    growth = token_growth(big)
    print(f"  {growth}  total {sum(growth)}; tool definitions alone: {definition_tokens(shop_tools(Shop()))} per call")

    print("\ntruncating tool results (list_orders returns whole orders, so results are long):")
    listy = [t for t in tasks if t.kind in ("latest_order", "total_spent", "cancel_all", "priciest_item")]
    for cap in (8000, 2000, 1000, 500):
        r = run_suite(listy, Limits(max_result_chars=cap), ToolStyle(verbose=True))
        print(f"  cap {cap:>5} characters: success {r['success']:.3f}, tokens {r['tokens']:.0f}")
    r = run_suite(listy, Limits(), ToolStyle(verbose=False))
    print(f"  concise results, no cap hit: success {r['success']:.3f}, tokens {r['tokens']:.0f}")

    path = Path("runs.jsonl")
    shop = Shop()
    t = run_agent(SimAgent(), SYSTEM, big.prompt, shop_tools(shop))
    print(f"\na recorded trajectory ({big.prompt!r}):")
    for s in t.steps:
        if s.kind == "model":
            print(f"  model  {s.output[:62]:<64}{s.input_tokens:>6} in {s.output_tokens:>4} out")
        else:
            print(f"  tool   {s.name}({json.dumps(s.input)[:50]})")
    print(f"  stopped: {t.stopped}; {t.model_calls} model calls, {t.tool_calls} tool calls, {t.tokens} tokens")
    if "--save" in __import__("sys").argv:
        t.save(path)
        print(f"  saved to {path}")


if __name__ == "__main__":
    main()
