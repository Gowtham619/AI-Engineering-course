"""Solutions to the exercises in lesson 9.1."""
from __future__ import annotations

import math

from aicourse.agent import run_agent
from aicourse.shop import SYSTEM, Shop, Task, check, make_tasks, shop_tools
from aicourse.simagent import SimAgent, classify
from agent_or_workflow import KNOWN, Run, agent, compare, workflow


# 1. Route known request types to the workflow and everything else to the agent.
def hybrid(task: Task, shop: Shop) -> Run:
    kind, _ = classify(task.prompt)
    if kind in KNOWN:
        return workflow(task, shop)
    run = agent(task, shop)
    return Run(run.reply, run.model_calls + 1, run.tool_calls, run.tokens)       # + the router call


# 2. Reliability budgets.
def max_steps_for(p: float, target: float) -> int:
    """The longest task (in steps) that still succeeds with probability >= target, at per-step reliability p."""
    return math.floor(math.log(target) / math.log(p))


def required_reliability(steps: int, target: float) -> float:
    """The per-step reliability needed for a task of `steps` steps to succeed with probability `target`."""
    return target ** (1 / steps)


# 3. How sensitive is the agent to its per-decision slip rate?
def slip_sweep(tasks: list[Task], slips=(0.0, 0.03, 0.10, 0.20), seeds=range(5)) -> list[tuple[float, float]]:
    rows = []
    for slip in slips:
        ok = []
        for seed in seeds:
            for task in tasks:
                shop = Shop()
                t = run_agent(SimAgent(seed=seed, slip=slip), SYSTEM, task.prompt, shop_tools(shop))
                ok.append(check(task, t.answer, shop).success)
        rows.append((slip, sum(ok) / len(ok)))
    return rows


if __name__ == "__main__":
    tasks = make_tasks()
    r = compare(tasks, hybrid)
    print(f"hybrid: all {r['all']:.2f}, model calls {r['model']:.2f}, tool calls {r['tools']:.2f}, tokens {r['tokens']:.0f}")
    for p in (0.99, 0.95):
        print(f"p = {p}: at most {max_steps_for(p, 0.9)} steps for 90% success")
    print(f"20 steps at 90% success need p = {required_reliability(20, 0.9):.4f}")
    multi = [t for t in tasks if t.kind in ("cancel_all", "priciest_item", "total_spent")]
    for slip, rate in slip_sweep(multi):
        print(f"slip {slip:.2f}: success {rate:.3f} on multi-step tasks")
