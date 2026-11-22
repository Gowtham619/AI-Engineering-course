"""Lesson 6.4: tools for a support assistant, and the loop that lets a model use them.

    uv run python tracks/06-prompt-and-context-engineering/lessons/04-tool-use/support_tools.py

The tool loop itself is in src/aicourse/tooluse.py. This file defines the tools,
a rule-based stand-in for the model, and the experiments.
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from typing import Literal

from aicourse.tooluse import Tool, ToolCall, Turn, assistant_content, run_tool_loop, tool

LATENCY = 0.0                                   # seconds each tool call takes; the timing experiment raises it


@dataclass
class Order:
    id: str
    status: str
    total: float
    refunded: bool = False


def make_orders(n: int = 50, seed: int = 0) -> dict[str, Order]:
    rng = random.Random(seed)
    ids = rng.sample(range(1000, 10000), n)
    return {f"A{i}": Order(f"A{i}", rng.choice(["processing", "shipped", "delivered", "delayed"]),
                           round(rng.uniform(10, 300), 2)) for i in ids}


ORDERS = make_orders()
HELP = {"returns": "Items can be returned within 30 days in their original packaging.",
        "delivery": "Standard delivery takes 3 to 5 working days; express takes 1 to 2.",
        "password": "Use 'Forgot password' on the sign-in page; the link is valid for one hour."}
REFUND_LOG: list[str] = []


# --- The tools. Each docstring is what the model reads: write it for the model. -------------------------------------------

@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order's status and total. Use this whenever the customer mentions an order number.

    Args:
        order_id: The order number, an "A" followed by four digits, such as A1234.
    """
    time.sleep(LATENCY)
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        raise KeyError(f"no order {order_id!r}; check the number with the customer")
    return {"order_id": order.id, "status": order.status, "total": order.total, "refunded": order.refunded}


@tool
def search_help(topic: Literal["returns", "delivery", "password"]) -> str:
    """Return the help-centre text for a topic. Use it to answer policy questions instead of guessing.

    Args:
        topic: One of the help-centre topics.
    """
    time.sleep(LATENCY)
    return HELP[topic]


@tool(side_effects=True)
def issue_refund(order_id: str, reason: Literal["late", "damaged", "not_received", "other"]) -> dict:
    """Refund an order in full. This moves money: use it only when the customer has asked for a refund
    and the order qualifies. Refunding an order that is already refunded does nothing.

    Args:
        order_id: The order number, such as A1234.
        reason: Why the order is being refunded.
    """
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        raise KeyError(f"no order {order_id!r}")
    if order.refunded:                                              # idempotent: a retry cannot refund twice
        return {"order_id": order.id, "refunded": True, "amount": 0.0, "note": "already refunded"}
    order.refunded = True
    REFUND_LOG.append(order.id)
    return {"order_id": order.id, "refunded": True, "amount": order.total, "reason": reason}


TOOLS = [lookup_order, search_help, issue_refund]


# --- A rule-based stand-in for the model -----------------------------------------------------------------------------------

ORDER_ID = re.compile(r"\bA\d{4}\b")


class SupportPolicy:
    """A deterministic ToolModel that behaves the way a good model is expected to: look up every order
    mentioned (in parallel), consult the help centre for policy questions, request a refund only when
    asked, then answer from the results. It is a stand-in for running the loop offline, not a model."""

    def step(self, system: str, messages: list[dict], tools: list[Tool]) -> Turn:
        question = messages[0]["content"]
        results = [b for m in messages if m["role"] == "user" and isinstance(m["content"], list)
                   for b in m["content"] if b.get("type") == "tool_result"]
        names = {t.name for t in tools}
        if not results:
            calls = [ToolCall(f"c{i}", "lookup_order", {"order_id": o}) for i, o in enumerate(ORDER_ID.findall(question))]
            for topic in HELP:
                if topic in question.lower() and "search_help" in names:
                    calls.append(ToolCall(f"h{len(calls)}", "search_help", {"topic": topic}))
            if calls:
                return Turn("", calls, "tool_use", assistant_content("", calls))
        elif "refund" in question.lower() and "issue_refund" in names and not any("refunded\": true" in str(r["content"])
                                                                                    and "amount" in str(r["content"])
                                                                                    for r in results):
            found = [o for o in ORDER_ID.findall(question) if not any(r.get("is_error") and o in r["content"]
                                                                      for r in results)]
            declined = any("declined" in str(r["content"]) for r in results)
            if found and not declined:
                calls = [ToolCall(f"r{i}", "issue_refund", {"order_id": o, "reason": "late"}) for i, o in enumerate(found)]
                return Turn("", calls, "tool_use", assistant_content("", calls))
        lines = [("Sorry, I could not do that: " if r.get("is_error") else "") + str(r["content"]) for r in results]
        answer = " ".join(lines) or "How can I help with your order?"
        return Turn(answer, [], "end_turn", assistant_content(answer, []))


class LoopingModel:
    """A model that never stops calling a tool: what the step limit is for."""

    def step(self, system: str, messages: list[dict], tools: list[Tool]) -> Turn:
        call = ToolCall(f"loop{len(messages)}", "search_help", {"topic": "delivery"})
        return Turn("", [call], "tool_use", assistant_content("", [call]))


# --- Checking tool definitions ---------------------------------------------------------------------------------------------

def lint_tool(t: Tool) -> list[str]:
    """Problems in a tool definition that make models misuse it."""
    problems = []
    if not re.fullmatch(r"[a-z]+(_[a-z]+)+", t.name):
        problems.append(f"{t.name}: name should be verb_noun in snake case, like lookup_order")
    if len(t.description.split()) < 8:
        problems.append(f"{t.name}: description is too short to say what it does and when to use it")
    for arg, schema in t.input_schema["properties"].items():
        if "description" not in schema and "enum" not in schema:
            problems.append(f"{t.name}: argument '{arg}' has no description")
    if t.side_effects and not re.search(r"(only when|do not|never|moves money|cannot be undone)", t.description, re.I):
        problems.append(f"{t.name}: changes something but its description does not say when not to use it")
    return problems


if __name__ == "__main__":
    first, second = list(ORDERS)[:2]
    system = "You are a support assistant. Use the tools; never guess order details."

    result = run_tool_loop(SupportPolicy(), system, f"Where are my orders {first} and {second}?", TOOLS)
    print(f"answer: {result.answer}\n{result.steps} model turns, {result.tool_calls} tool calls, stopped: {result.stopped}")

    LATENCY = 0.3                             # module-level: the tools read it
    question = f"Where are {first} and {second}, and what is the returns and delivery policy?"
    for parallel in (False, True):
        r = run_tool_loop(SupportPolicy(), system, question, TOOLS, parallel=parallel)
        print(f"4 tool calls taking 0.3 s each, {'in parallel' if parallel else 'one after another'}: {r.seconds:.2f} s")
    LATENCY = 0.0

    bad = run_tool_loop(SupportPolicy(), system, "Where is my order A0000?", TOOLS)
    print(f"\nunknown order -> {bad.answer}")
    print(f"looping model -> stopped: {run_tool_loop(LoopingModel(), system, 'hi', TOOLS, max_steps=5).stopped}")

    target = list(ORDERS)[2]
    declined = run_tool_loop(SupportPolicy(), system, f"My order {target} is late, I want a refund.", TOOLS,
                             approve=lambda call: False)
    print(f"\nrefund, approval refused -> {declined.answer}\n  refunds issued: {REFUND_LOG}")
    approved = run_tool_loop(SupportPolicy(), system, f"My order {target} is late, I want a refund.", TOOLS,
                             approve=lambda call: True)
    again = run_tool_loop(SupportPolicy(), system, f"My order {target} is late, I want a refund.", TOOLS,
                          approve=lambda call: True)
    print(f"refund, approved -> {approved.answer}\nsame request again -> {again.answer}\n  refunds issued: {REFUND_LOG}")

    @tool
    def data(x: str) -> str:
        """Gets data."""
        return x

    for t in TOOLS + [data]:
        print(f"lint {t.name}: {lint_tool(t) or 'ok'}")
