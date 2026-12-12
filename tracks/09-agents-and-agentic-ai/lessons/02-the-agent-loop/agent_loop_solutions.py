"""Solutions to the exercises in lesson 9.2."""
from __future__ import annotations

import statistics

from aicourse.agent import Limits, run_agent
from aicourse.shop import SYSTEM, Shop, Task, ToolStyle, check, make_tasks, shop_tools
from aicourse.simagent import SimAgent
from aicourse.tooluse import Turn, assistant_content


# 1. Parallel versus one tool call per turn.
class OneCallPerTurn:
    """Wraps a model and keeps only the first tool call of each turn, as if the model could not call in parallel."""

    def __init__(self, model) -> None:
        self.model = model

    def step(self, system, messages, tools) -> Turn:
        turn = self.model.step(system, messages, tools)
        if len(turn.tool_calls) <= 1:
            return turn
        first = turn.tool_calls[:1]
        return Turn(turn.text, first, turn.stop_reason, assistant_content(turn.text, first))


def parallel_vs_sequential(tasks: list[Task]) -> dict[str, tuple[float, float, float]]:
    out = {}
    for name, wrap in (("parallel", lambda m: m), ("one call per turn", OneCallPerTurn)):
        ok, model, tokens = [], [], []
        for task in tasks:
            shop = Shop()
            t = run_agent(wrap(SimAgent()), SYSTEM, task.prompt, shop_tools(shop))
            ok.append(check(task, t.answer, shop).success)
            model.append(t.model_calls)
            tokens.append(t.tokens)
        out[name] = (sum(ok) / len(ok), statistics.mean(model), statistics.mean(tokens))
    return out


# 2. The cost tail.
def tail_report(tasks: list[Task], limits: Limits, seeds=range(3)) -> dict[str, float]:
    tokens = []
    for seed in seeds:
        for task in tasks:
            shop = Shop()
            t = run_agent(SimAgent(seed=seed, fix_bare=0.1), SYSTEM, task.prompt, shop_tools(shop, ToolStyle(errors="bare")), limits)
            tokens.append(t.tokens)
    tokens.sort()
    pick = lambda q: tokens[min(len(tokens) - 1, int(q * len(tokens)))]
    return {"p50": pick(0.5), "p95": pick(0.95), "p99": pick(0.99), "max": tokens[-1], "mean": statistics.mean(tokens)}


# 3. Compaction: replace old, long tool results with a stub before each model call.
class Compacting:
    """Before each call, tool results older than the latest turn and longer than `min_chars` become a stub."""

    def __init__(self, model, min_chars: int = 200) -> None:
        self.model, self.min_chars = model, min_chars

    def step(self, system, messages, tools) -> Turn:
        compacted = []
        last_results = max((i for i, m in enumerate(messages) if m["role"] == "user" and isinstance(m["content"], list)), default=-1)
        for i, m in enumerate(messages):
            if m["role"] == "user" and isinstance(m["content"], list) and i != last_results:
                m = {**m, "content": [{**b, "content": f"[old result removed, {len(b['content'])} characters]"}
                                      if len(str(b["content"])) > self.min_chars else b for b in m["content"]]}
            compacted.append(m)
        return self.model.step(system, compacted, tools)


def compaction_effect(tasks: list[Task], min_chars: int = 200) -> dict[str, tuple[float, float]]:
    out = {}
    for name, wrap in (("full history", lambda m: m), (f"stub results over {min_chars} chars", lambda m: Compacting(m, min_chars))):
        ok, tokens, stops = [], [], []
        for task in tasks:
            shop = Shop()
            t = run_agent(wrap(SimAgent()), SYSTEM, task.prompt, shop_tools(shop))
            ok.append(check(task, t.answer, shop).success)
            tokens.append(t.tokens)
            stops.append(t.stopped)
        out[name] = (sum(ok) / len(ok), statistics.mean(tokens), stops.count("step_limit"))
    return out


if __name__ == "__main__":
    tasks = make_tasks()
    pricey = [t for t in tasks if t.kind in ("priciest_item", "cancel_all")]
    for name, (s, m, tok) in parallel_vs_sequential(pricey).items():
        print(f"{name:<20} success {s:.3f}, model calls {m:.2f}, tokens {tok:.0f}")
    for name, limits in (("no limit", __import__("aicourse.agent", fromlist=["Limits"]).Limits(max_steps=50, max_repeats=0)),
                         ("step 12 + repeat stop", Limits(max_steps=12, max_repeats=3))):
        r = tail_report(tasks, limits)
        print(f"{name:<22} " + ", ".join(f"{k} {v:.0f}" for k, v in r.items()))
    for name, (s, tok, stuck) in compaction_effect(tasks).items():
        print(f"{name:<30} success {s:.3f}, tokens {tok:.0f}, runs hitting the step limit {stuck}")
