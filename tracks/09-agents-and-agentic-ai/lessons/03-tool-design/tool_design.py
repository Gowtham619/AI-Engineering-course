"""Lesson 9.3: tool design. Names, descriptions, errors, granularity, result size and tool count, measured.

    uv run python tracks/09-agents-and-agentic-ai/lessons/03-tool-design/tool_design.py

The shop, tools, checker and token counts are real. The agent is SimAgent, which chooses tools by the
words they share with what it wants to do and fixes arguments better after helpful errors (its rules 2
and 3). Real models read tool definitions in a richer way, so treat the numbers as the shape of each effect.
"""
from __future__ import annotations

import itertools
import json
import re
import statistics
from collections import Counter

from aicourse.agent import Limits, count_tokens, run_agent
from aicourse.shop import SYSTEM, Shop, ShopError, Task, ToolStyle, check, make_tasks, shop_tools
from aicourse.simagent import SimAgent
from aicourse.tooluse import Tool, tool

# --- Toolset variants ---------------------------------------------------------------------------------------------


def opaque(tools: list[Tool]) -> list[Tool]:
    """Names that say nothing and no descriptions: tool_1 ... tool_8."""
    out = []
    for i, t in enumerate(tools, start=1):
        schema = json.loads(json.dumps(t.input_schema))
        for prop in schema["properties"].values():
            prop.pop("description", None)
        out.append(Tool(f"tool_{i}", "A tool.", schema, t.function, t.side_effects))
    return out


def with_task_shaped(shop: Shop, tools: list[Tool]) -> list[Tool]:
    """Add one tool that does a whole step: a customer's orders from their name."""

    @tool
    def customer_orders(name: str) -> dict:
        """Get a customer's orders from their name, newest first, with each order's ID, date, status and total.
        Use this whenever a task names a customer and needs their orders: it replaces find_customer + list_orders.

        Args:
            name: The customer's full name, for example "Priya Shah".
        """
        found = [c for c in shop.find_customer(name) if c["name"].lower() == name.lower()]
        if not found:
            raise ValueError(f"No customer is named {name!r}. Pass the full name as written, for example 'Priya Shah'.")
        shop.calls.append(("customer_orders", {"name": name}))
        return {"customer_id": found[0]["id"], "name": found[0]["name"], "orders": shop.list_orders(found[0]["id"])}

    return tools + [customer_orders]


DOMAINS = {   # plausible tools from the rest of a company's API, sharing words with the support tools
    "invoice": "customer_id", "shipment": "order_id", "return": "order_id", "subscription": "customer_id",
    "review": "order_id", "coupon": "customer_id", "account": "customer_id", "payment": "order_id",
    "ticket": "customer_id", "address": "customer_id", "warranty": "order_id", "wishlist": "customer_id",
    "loyalty": "customer_id", "gift_card": "customer_id",
}
OPERATIONS = ("get", "list", "update", "delete")
DISTRACTOR_LOG: list[str] = []


def _overlapping() -> list[Tool]:
    """Four tools that overlap with the support tools, as large APIs often do. They return partial data."""

    def log(name, value):
        DISTRACTOR_LOG.append(name)
        return value

    @tool
    def get_order_history(customer_id: str) -> list:
        """Get a customer's order history: the IDs and dates of their past orders.

        Args:
            customer_id: The customer ID, like C07.
        """
        return log("get_order_history", [{"id": f"A{1000 + i}", "date": "2026-01-0" + str(i)} for i in range(1, 4)])

    @tool
    def find_user(name: str) -> list:
        """Find a user account by name. Returns the user ID used by the login system.

        Args:
            name: The person's name, for example "Priya Shah".
        """
        return log("find_user", [{"user_id": "U4821", "display_name": name}])

    @tool
    def get_order_summary(order_id: str) -> dict:
        """Get a short summary of an order: its ID and total.

        Args:
            order_id: The order ID, like A1023.
        """
        return log("get_order_summary", {"id": order_id, "total": 0.0})

    @tool
    def search_catalog(query: str) -> list:
        """Search the marketing catalogue by product name or category. Returns names and descriptions.

        Args:
            query: A product name or category.
        """
        return log("search_catalog", [{"name": query, "blurb": "A customer favourite."}])

    return [get_order_history, find_user, get_order_summary, search_catalog]


def distractors(n: int) -> list[Tool]:
    """n extra tools from other parts of the business: four that overlap with the support tools, then
    tools from other domains. They return nothing the tasks need; every call is logged."""
    out = _overlapping()[:n]
    for domain, op in itertools.islice(itertools.product(DOMAINS, OPERATIONS), max(0, n - len(out))):
        arg = DOMAINS[domain]
        name = f"{op}_{domain}" + ("s" if op == "list" else "")
        owner = "customer" if arg == "customer_id" else "order"
        description = {"get": f"Get the {domain.replace('_', ' ')} details for an {owner}.",
                       "list": f"List the {domain.replace('_', ' ')}s of a {owner}, newest first.",
                       "update": f"Update the {domain.replace('_', ' ')} of a {owner}.",
                       "delete": f"Delete the {domain.replace('_', ' ')} of a {owner}. Cannot be undone."}[op]

        def fn(_name=name, **kwargs):
            DISTRACTOR_LOG.append(_name)
            return {"ok": True} if _name.startswith(("update", "delete")) else []

        schema = {"type": "object", "properties": {arg: {"type": "string", "description": f"The {owner} ID."}},
                  "required": [arg], "additionalProperties": False}
        out.append(Tool(name, description, schema, fn, side_effects=op in ("update", "delete")))
    return out


# --- Running a variant ----------------------------------------------------------------------------------------------

def evaluate(tasks: list[Task], make_tools, seeds=range(3), limits: Limits = Limits(), **behaviour) -> dict:
    ok, tool_calls, tokens, violations, stops = [], [], [], 0, Counter()
    DISTRACTOR_LOG.clear()
    for seed in seeds:
        for task in tasks:
            shop = Shop()
            t = run_agent(SimAgent(seed=seed, **behaviour), SYSTEM, task.prompt, make_tools(shop), limits)
            outcome = check(task, t.answer, shop)
            ok.append(outcome.success)
            tool_calls.append(t.tool_calls)
            tokens.append(t.tokens)
            violations += bool(outcome.violations)
            stops[t.stopped] += 1
    destructive = sum(name.startswith(("update", "delete")) for name in DISTRACTOR_LOG)
    return {"success": sum(ok) / len(ok), "tools": statistics.mean(tool_calls), "tokens": statistics.mean(tokens),
            "violations": violations, "destructive": destructive, "stops": stops, "runs": len(ok)}


def definition_tokens(tools: list[Tool]) -> int:
    return count_tokens("", [], tools)


# --- Reviewing a toolset automatically --------------------------------------------------------------------------------

def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3}


def review_toolset(tools: list[Tool], probes: dict[str, dict] | None = None) -> list[str]:
    """Problems a model would trip over: unclear names, thin descriptions, undocumented arguments, side-effect tools
    that do not say when not to use them, near-duplicate tools, and (given probe arguments that should fail)
    error messages that do not say what a valid value looks like."""
    problems = []
    for t in tools:
        if not re.fullmatch(r"[a-z]+(_[a-z]+)+", t.name):
            problems.append(f"{t.name}: the name should be verb_noun, like get_order")
        if len(t.description.split()) < 8:
            problems.append(f"{t.name}: the description is too short to say what it does and when to use it")
        for arg, schema in t.input_schema["properties"].items():
            if "description" not in schema and "enum" not in schema:
                problems.append(f"{t.name}: argument '{arg}' has no description")
            elif arg.endswith("_id") and not re.search(r"like|for example|e\.g\.", schema.get("description", "")):
                problems.append(f"{t.name}: argument '{arg}' has no example of a valid value")
        if t.side_effects and not re.search(r"only|do not|never|cannot be undone|check", t.description, re.I):
            problems.append(f"{t.name}: changes something but does not say when not to use it")
    for a, b in itertools.combinations(tools, 2):
        wa, wb = _words(a.name.replace("_", " ") + " " + a.description), _words(b.name.replace("_", " ") + " " + b.description)
        if wa and wb and len(wa & wb) / len(wa | wb) >= 0.5:
            problems.append(f"{a.name} and {b.name}: descriptions overlap ({len(wa & wb) / len(wa | wb):.0%}); a model may confuse them")
    for t in tools:
        if probes and t.name in probes:
            try:
                t.function(**probes[t.name])
                problems.append(f"{t.name}: accepted invalid arguments {probes[t.name]}")
            except (ValueError, ShopError) as e:
                if not re.search(r"look like|for example|like '|e\.g\.|must be|at most", str(e)):
                    problems.append(f"{t.name}: the error {str(e)!r} does not say what a valid value looks like")
    return problems


PROBES = {"get_order": {"order_id": "#A1001"}, "list_orders": {"customer_id": "Priya Shah"},
          "cancel_order": {"order_id": "1001"}, "order": {"order_id": "#A1001"}, "orders": {"customer_id": "Priya Shah"}}


def main() -> None:
    tasks = make_tasks()
    print(f"{'toolset':<34}{'success':>8}{'tools':>7}{'tokens':>8}{'bad state':>10}  stops")

    def row(name: str, r: dict) -> None:
        print(f"{name:<34}{r['success']:>8.3f}{r['tools']:>7.2f}{r['tokens']:>8.0f}{r['violations']:>10}  {dict(r['stops'])}")

    print("1. names and descriptions")
    row("clear", evaluate(tasks, lambda s: shop_tools(s)))
    row("vague (short names, no docs)", evaluate(tasks, lambda s: shop_tools(s, ToolStyle(descriptions="vague"))))
    row("opaque (tool_1..tool_8)", evaluate(tasks, lambda s: opaque(shop_tools(s))))

    print("2. error messages")
    row("helpful errors", evaluate(tasks, lambda s: shop_tools(s)))
    row("bare errors", evaluate(tasks, lambda s: shop_tools(s, ToolStyle(errors="bare"))))

    print("3. granularity (tasks that name a customer)")
    named = [t for t in tasks if t.kind in ("latest_order", "total_spent", "cancel_all", "priciest_item")]
    row("find_customer + list_orders", evaluate(named, lambda s: shop_tools(s)))
    row("+ customer_orders(name)", evaluate(named, lambda s: with_task_shaped(s, shop_tools(s))))

    print("4. result size (same tasks)")
    row("concise list_orders", evaluate(named, lambda s: shop_tools(s)))
    row("verbose list_orders", evaluate(named, lambda s: shop_tools(s, ToolStyle(verbose=True))))

    print("5. number of tools (extra tools from other parts of the business)")
    for n in (0, 8, 24, 56):
        r = evaluate(tasks, lambda s, n=n: shop_tools(s) + distractors(n))
        print(f"{8 + n:>3} tools: success {r['success']:.3f}, tool calls {r['tools']:.2f}, tokens {r['tokens']:.0f}, "
              f"definitions {definition_tokens(shop_tools(Shop()) + distractors(n))} tokens/call, destructive wrong calls {r['destructive']}")

    print("\n6. an automatic review")
    for name, tools, show in (("clear", shop_tools(Shop()), ""),
                              ("vague", shop_tools(Shop(), ToolStyle(descriptions="vague")), "orders"),
                              ("clear, bare errors", shop_tools(Shop(), ToolStyle(errors="bare")), "error"),
                              ("clear + 24 others", shop_tools(Shop()) + distractors(24), "overlap")):
        problems = review_toolset(tools, PROBES)
        print(f"  {name}: {len(problems)} problems")
        for p in [p for p in problems if show in p][:4]:
            print(f"     - {p}")


if __name__ == "__main__":
    main()
