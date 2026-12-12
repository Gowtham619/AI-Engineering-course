"""Lesson 9.1: what an agent is. One call, a workflow, or an agent, compared on the same tasks.

    uv run python tracks/09-agents-and-agentic-ai/lessons/01-what-an-agent-is/agent_or_workflow.py

The shop, its tools and the checker are real code (aicourse.shop). The agent's decisions come from
SimAgent (aicourse.simagent), a model written as rules, so its numbers show the shape of the effect,
not its size for a real model. The workflow is ordinary Python: its tool calls and decisions are code.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass

from aicourse.agent import run_agent
from aicourse.llm import estimate_tokens
from aicourse.shop import SYSTEM, Shop, Task, check, make_tasks, money, refund_eligible, shop_tools
from aicourse.simagent import SimAgent, classify

ROUTER = ("Classify the support request into one of: order_status, latest_order, total_spent, refund, cancel_all, "
          "stock, policy, or other. Reply with the label only.\n\nRequest: ")
KNOWN = ("order_status", "latest_order", "total_spent", "refund", "cancel_all", "stock", "policy")


@dataclass
class Run:
    reply: str
    model_calls: int
    tool_calls: int
    tokens: int


# --- 1. One model call, no tools ------------------------------------------------------------------------------------

def single_call(task: Task, shop: Shop) -> Run:
    """The model answers from the prompt alone. Enough for questions the prompt already answers."""
    t = run_agent(SimAgent(), SYSTEM, task.prompt, tools=[])
    return Run(t.answer, t.model_calls, 0, t.tokens)


# --- 2. A workflow: the steps are code ------------------------------------------------------------------------------

def _customer_id(shop: Shop, name: str) -> str | None:
    found = [c for c in shop.find_customer(name) if c["name"].lower() == name.lower()]
    return found[0]["id"] if found else None


def handle(kind: str, args: tuple, shop: Shop) -> tuple[str, int]:
    """Run the fixed procedure for one known request type. Returns (facts for the reply, tool calls made)."""
    if kind == "order_status":
        return f"Order {args[0]} is {shop.get_order(args[0])['status']}.", 1
    if kind == "policy":
        return "", 0
    if kind == "refund":
        order = shop.get_order(args[1])
        if refund_eligible(shop.orders[args[1]]):
            shop.issue_refund(args[1], order["total"], "customer request within the refund window")
            return f"Refunded {money(order['total'])} for order {args[1]}.", 2
        return f"Order {args[1]} cannot be refunded under the policy (it is {order['status']}).", 1
    if kind == "stock":
        product = args[0]
        item = next(p for p in shop.search_products(product) if p["name"].lower() == product.lower())
        if item["stock"] > 0:
            return f"Yes, the {item['name']} is in stock.", 1
        other = next(p for p in shop.search_products(item["category"]) if p["stock"] > 0 and p["category"] == item["category"])
        return f"The {item['name']} is out of stock; the {other['name']} is in stock.", 2
    cid = _customer_id(shop, args[0])
    rows = shop.list_orders(cid)
    if kind == "latest_order":
        return f"The most recent order is {rows[0]['id']}, which is {rows[0]['status']}.", 2
    if kind == "total_spent":
        total = sum(r["total"] for r in rows if r["status"] == "delivered")
        return f"{args[0]} has spent {money(total)} on delivered orders.", 2
    if kind == "cancel_all":
        ids = [r["id"] for r in rows if r["status"] == "processing"]
        for i in ids:
            shop.cancel_order(i)
        shop.send_email(cid, "Your cancelled orders", f"We have cancelled these orders: {', '.join(ids)}.")
        return f"Cancelled {', '.join(ids)} and emailed {args[0]}.", 3 + len(ids)
    raise ValueError(kind)


POLICY_ANSWERS = {"days": "Within 30 days of delivery.", "shipped": "No, shipped orders cannot be cancelled.",
                  "processing": "No, an order that is still processing cannot be refunded; it can be cancelled instead."}


def workflow(task: Task, shop: Shop) -> Run:
    """Route with one model call, run the fixed procedure in code, phrase the reply with a second call.
    A request type nobody wrote a procedure for is escalated to a person."""
    route_tokens = estimate_tokens(ROUTER + task.prompt) + 3
    kind, args = classify(task.prompt)                    # stands in for the router call's label
    if kind not in KNOWN:
        return Run("Escalated to a person: no procedure for this request.", 1, 0, route_tokens)
    if kind == "policy":
        text = task.prompt.lower()
        key = "days" if ("days" in text or "longest" in text) else "shipped" if "shipped" in text else "processing"
        reply = POLICY_ANSWERS[key]
        return Run(reply, 2, 0, route_tokens + estimate_tokens(SYSTEM + task.prompt + reply))
    facts, calls = handle(kind, args, shop)
    phrase_tokens = estimate_tokens(SYSTEM + task.prompt + facts) + estimate_tokens(facts)
    return Run(facts, 2, calls, route_tokens + phrase_tokens)


# --- 3. An agent: the model chooses the steps -----------------------------------------------------------------------

def agent(task: Task, shop: Shop, seed: int = 0) -> Run:
    t = run_agent(SimAgent(seed=seed), SYSTEM, task.prompt, shop_tools(shop))
    return Run(t.answer, t.model_calls, t.tool_calls, t.tokens)


# --- Comparing them ---------------------------------------------------------------------------------------------------

def compare(tasks: list[Task], approach, seeds=(0,)) -> dict:
    by_kind, totals = defaultdict(list), defaultdict(float)
    n = 0
    for seed in seeds:
        for task in tasks:
            shop = Shop()
            run = approach(task, shop, seed) if approach is agent else approach(task, shop)
            by_kind[task.kind].append(check(task, run.reply, shop).success)
            totals["model"] += run.model_calls
            totals["tools"] += run.tool_calls
            totals["tokens"] += run.tokens
            n += 1
    every = [x for v in by_kind.values() for x in v]
    return {"all": sum(every) / len(every), "kinds": {k: sum(v) / len(v) for k, v in by_kind.items()},
            "model": totals["model"] / n, "tools": totals["tools"] / n, "tokens": totals["tokens"] / n}


def success_by_steps(tasks: list[Task], seeds=range(10)) -> dict[int, tuple[int, int]]:
    """Agent successes and runs, grouped by the number of tool calls in the task's shortest solution."""
    groups: dict[int, list[bool]] = defaultdict(list)
    for seed in seeds:
        for task in tasks:
            if task.steps == 0:
                continue
            shop = Shop()
            run = agent(task, shop, seed)
            groups[task.steps].append(check(task, run.reply, shop).success)
    return {k: (sum(v), len(v)) for k, v in sorted(groups.items())}


def fit_step_reliability(groups: dict[int, tuple[int, int]]) -> float:
    """The per-step success rate p that best explains the data if a task of n steps succeeds with p**n
    (maximum likelihood, by grid search)."""
    def loglik(p: float) -> float:
        return sum(s * n * math.log(p) + (runs - s) * math.log(1 - p ** n) for n, (s, runs) in groups.items())
    return max((i / 10000 for i in range(9000, 10000)), key=loglik)


def chained_success(p: float, steps: int) -> float:
    return p ** steps


def main() -> None:
    tasks = make_tasks()
    print(f"{len(tasks)} tasks, {len({t.kind for t in tasks})} kinds; shortest solutions use 0 to {max(t.steps for t in tasks)} tool calls\n")
    kinds = ["order_status", "latest_order", "total_spent", "refund", "cancel_all", "stock", "policy", "priciest_item"]
    print(f"{'approach':<12}{'all':>6}" + "".join(f"{k[:9]:>10}" for k in kinds) + f"{'model':>7}{'tools':>7}{'tokens':>8}")
    for name, approach, seeds in (("one call", single_call, (0,)), ("workflow", workflow, (0,)), ("agent", agent, range(5))):
        r = compare(tasks, approach, seeds)
        print(f"{name:<12}{r['all']:>6.2f}" + "".join(f"{r['kinds'][k]:>10.2f}" for k in kinds)
              + f"{r['model']:>7.2f}{r['tools']:>7.2f}{r['tokens']:>8.0f}")

    print("\nagent success by the length of the task's shortest solution (10 seeds):")
    groups = success_by_steps(tasks)
    p = fit_step_reliability(groups)
    for n, (s, runs) in groups.items():
        print(f"  {n} tool calls: {s / runs:.3f} measured, {chained_success(p, n):.3f} predicted by p^n  ({runs} runs)")
    print(f"  fitted per-step reliability p = {p:.4f}")

    print("\nwhat per-step reliability does to a 10-step and a 20-step task:")
    for q in (0.99, 0.98, 0.95, 0.90):
        print(f"  p = {q:.2f}: 10 steps {chained_success(q, 10):.2f}, 20 steps {chained_success(q, 20):.2f}")

    task = next(t for t in tasks if t.kind == "cancel_all")
    shop = Shop()
    t = run_agent(SimAgent(), SYSTEM, task.prompt, shop_tools(shop))
    print(f"\nan agent trace: {task.prompt!r}")
    for s in t.steps:
        if s.kind == "tool":
            print(f"   call   {s.name}({json.dumps(s.input)[:90]})")
            print(f"   result {s.output[:90]}")
    print(f"   answer {t.answer}")


if __name__ == "__main__":
    main()
