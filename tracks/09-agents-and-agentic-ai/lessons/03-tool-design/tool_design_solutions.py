"""Solutions to the exercises in lesson 9.3."""
from __future__ import annotations

from aicourse.bm25 import BM25
from aicourse.shop import Shop, Task, make_tasks, shop_tools
from aicourse.tooluse import Tool
from tool_design import PROBES, definition_tokens, distractors, evaluate, review_toolset


# 1. Fix what the review found in the clear toolset.
def fixed_tools(shop: Shop) -> list[Tool]:
    better = {
        "cancel_order": ("Cancel an order that is still processing (not yet shipped). Use it only when the customer or "
                         "the task asks for a cancellation; it fails for shipped, delivered or cancelled orders."),
        "send_email": ("Send an email to a customer. Use it only when the task asks you to contact the customer, and "
                       "only once per task; include every fact the customer needs, such as order IDs."),
    }
    out = []
    for t in shop_tools(shop):
        name = "calculate_total" if t.name == "calculator" else t.name
        out.append(Tool(name, better.get(t.name, t.description), t.input_schema, t.function, t.side_effects))
    return out


# 2. Tool retrieval: give the model only the tools relevant to the task.
class ToolRetriever:
    """Index tool names and descriptions with BM25; pick the k most relevant tools for each task."""

    def __init__(self, tools: list[Tool]) -> None:
        self.tools = {t.name: t for t in tools}
        self.index = BM25().add_all({t.name: f"{t.name.replace('_', ' ')} {t.description}" for t in tools})

    def select(self, task: str, k: int = 8) -> list[Tool]:
        return [self.tools[name] for name, _ in self.index.search(task, k)]


def retrieval_recall(tasks: list[Task], tools: list[Tool], k: int) -> float:
    """How often the selected tools include every tool the task's shortest solution uses."""
    retriever = ToolRetriever(tools)
    hits = [all(name in {t.name for t in retriever.select(task.prompt, k)} for name, _ in task.gold_calls) for task in tasks]
    return sum(hits) / len(hits)


def with_retrieval(task_prompt: str, k: int):
    def make(shop: Shop) -> list[Tool]:
        return ToolRetriever(shop_tools(shop) + distractors(56)).select(task_prompt, k)
    return make


def with_pinned(task_prompt: str, k: int):
    """The eight support tools always, plus the k most relevant of the rest."""
    def make(shop: Shop) -> list[Tool]:
        return shop_tools(shop) + ToolRetriever(distractors(56)).select(task_prompt, k)
    return make


def retrieval_effect(tasks: list[Task], k: int = 8) -> dict[str, tuple[float, float]]:
    full = evaluate(tasks, lambda s: shop_tools(s) + distractors(56), seeds=range(1))
    out = {"all 64 tools": (full["success"], full["tokens"])}
    for name, make in ((f"top {k} by BM25", with_retrieval), ("8 pinned + top 4", lambda p, _k: with_pinned(p, 4))):
        ok, tokens = [], []
        for task in tasks:
            r = evaluate([task], make(task.prompt, k), seeds=range(1))
            ok.append(r["success"])
            tokens.append(r["tokens"])
        out[name] = (sum(ok) / len(ok), sum(tokens) / len(tokens))
    return out


# 3. Audit every tool's errors with a probe that should fail.
ALL_PROBES = {**PROBES, "find_customer": {"name": ""}, "search_products": {"query": "?"},
              "issue_refund": {"order_id": "A1001", "amount": 1e6, "reason": "x"},
              "send_email": {"customer_id": "Priya", "subject": "s", "body": "b"}, "calculator": {"expression": "2 ** 8"}}


if __name__ == "__main__":
    tasks = make_tasks()
    print(f"review of the fixed toolset: {review_toolset(fixed_tools(Shop()), PROBES) or 'no problems'}")
    r = evaluate(tasks, fixed_tools)
    print(f"fixed toolset: success {r['success']:.3f}, tool calls {r['tools']:.2f}")
    every = shop_tools(Shop()) + distractors(56)
    for k in (4, 8, 12):
        print(f"tool retrieval, top {k:>2} of 64: every needed tool selected for {retrieval_recall(tasks, every, k):.2f} of tasks")
    for name, (s, tok) in retrieval_effect(tasks).items():
        print(f"{name:<16} success {s:.3f}, tokens {tok:.0f}")
    print(f"definitions: 64 tools {definition_tokens(every)} tokens, 8 tools {definition_tokens(every[:8])}")
    audit = [p for p in review_toolset(shop_tools(Shop()), ALL_PROBES) if "error" in p or "accepted" in p]
    print("error audit:", audit or "every probed error says what a valid value looks like")
    bare = [p for p in review_toolset(shop_tools(Shop(), __import__("aicourse.shop", fromlist=["ToolStyle"]).ToolStyle(errors="bare")), ALL_PROBES)
            if "error" in p]
    print(f"error audit with bare errors: {len(bare)} tools fail")
