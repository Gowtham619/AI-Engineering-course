"""Lesson 8.8: agentic RAG. Retrieval as tools, chosen and repeated by an agent loop.

    uv run python tracks/08-rag/lessons/08-agentic-rag/agentic_rag.py

The loop, the tools and the evaluation are real (aicourse.tooluse, lesson 6.4). The agent's decisions come
from SimRAGAgent, a policy written as rules (below), so the run is offline, free and repeatable; the same
loop and tools run with a real model through ClaudeToolModel (`AICOURSE_LLM=claude`, costs money). Final
answers come from the simulated reader (lesson 8.1). Treat the agent's numbers as the shape of the effect.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Literal

from aicourse.docset import Question, load_docset
from aicourse.rag import INSTRUCTIONS, Chunk, Retriever, guide_chunks, supports_found
from aicourse.reader import ATTRIBUTES, PARTNER, PRODUCT, SimReader, answer_correct, attribute_of, rag_prompt
from aicourse.tooluse import Tool, ToolCall, Turn, assistant_content, run_tool_loop, tool


# --- The tools ---------------------------------------------------------------------------------------------------------

class Toolbox:
    """Three tools over the documentation: passage search, a product list, and a structured product table.
    Every chunk returned by search is remembered, so retrieval recall can be measured afterwards."""

    def __init__(self, docset, retriever: Retriever) -> None:
        self.retriever, self.seen = retriever, {}
        self.products = sorted(g.product for g in docset.guides.values())
        self.table = {g.product: {"kind": g.product.split()[-1], "weight": g.facts["weight"], "price": g.facts["price"],
                                  "battery": g.facts["battery"], "warranty": g.facts["warranty"], "water": g.facts["water"]}
                      for g in docset.guides.values()}

    def reset(self) -> None:
        self.seen = {}

    def tools(self) -> list[Tool]:
        box = self

        @tool
        def search_docs(query: str) -> str:
            """Search the product guides. Returns the 3 most relevant sections, each with its guide and section
            name. Use one specific question per search, naming the product.

            Args:
                query: A search query, for example "warranty of the Nova phone".
            """
            chunks = box.retriever.search(query, 3)
            for c in chunks:
                box.seen[c.id] = c
            return json.dumps([{"source": c.label, "text": c.text} for c in chunks])

        @tool
        def list_products() -> str:
            """List the exact names of every product with a guide. Use it when a product name in the question
            may be misspelled or a search returns nothing about it."""
            return json.dumps(box.products)

        @tool
        def query_products(field: Literal["weight", "price", "battery", "warranty", "water"],
                           kind: Literal["any", "phone", "tablet", "watch", "earbuds", "camera", "speaker"]) -> str:
            """Return every product (optionally of one kind) with the value of one field, sorted from highest
            to lowest. Use it for questions about all products: the heaviest, the cheapest, how many have X.

            Args:
                field: The field to return.
                kind: A product kind, or "any" for all products.
            """
            rows = [(p, r[field]) for p, r in box.table.items() if kind == "any" or r["kind"] == kind]
            return json.dumps(sorted(rows, key=lambda row: str(row[1]).zfill(6), reverse=True))

        return [search_docs, list_products, query_products]


# --- A simulated agent policy ----------------------------------------------------------------------------------------------

@dataclass
class Policy:
    max_searches: int = 4
    early_stop: float = 0.10          # chance of answering after one search when a second was needed
    self_correct: bool = True         # check for misspelled products
    use_table: bool = True            # use query_products for aggregates


class SimRAGAgent:
    """A ToolModel whose decisions follow written rules, copying what a capable model does with these tools:

    1. Aggregate question (heaviest of all, cheapest, how many): call query_products and answer from the rows.
    2. Otherwise search for the question as asked.
    3. After a search, if no result mentions the product asked about, call list_products and retry with the
       closest name (self-correction); a typo'd product otherwise finds nothing.
    4. If a result says the product "uses the same charger as" another, and the question asks about that
       other product, search for the attribute of the partner (a second hop).
    5. Comparison: search for each product's weight that has not been seen yet.
    6. Stop when no rule asks for another call or after `max_searches`; with probability `early_stop` it
       answers straight after the first search (real agents sometimes stop too soon).
    7. The answer: the reader (SimReader) answers the resolved question from every passage gathered.
    """

    def __init__(self, policy: Policy | None = None, reader=None) -> None:
        self.policy, self.reader = policy or Policy(), reader or SimReader()

    def step(self, system: str, messages: list[dict], tools: list[Tool]) -> Turn:
        question = messages[0]["content"]
        rng = random.Random(hashlib.sha256(question.encode()).digest())
        calls = [b for m in messages if m["role"] == "assistant" for b in m["content"] if b["type"] == "tool_use"]
        results = {b["tool_use_id"]: b["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], list)
                   for b in m["content"]}
        history = [(c["name"], c["input"], json.loads(results[c["id"]])) for c in calls if c["id"] in results]
        passages = [p for name, _, out in history if name == "search_docs" for p in out]
        searches = sum(name == "search_docs" for name, _, _ in history)
        lowered = question.lower()

        def call(name: str, **arguments) -> Turn:
            c = ToolCall(f"call_{len(calls)}", name, arguments)
            return Turn("", [c], "tool_use", assistant_content("", [c]))

        def answer(text: str) -> Turn:
            return Turn(text, [], "end_turn", assistant_content(text, []))

        # rule 1: aggregates
        aggregate = re.search(r"which (\w+) is the (heaviest|cheapest)|how many products have a water resistance of (\w+)", lowered)
        if aggregate and self.policy.use_table:
            table = next((out for name, _, out in history if name == "query_products"), None)
            if table is None:
                kind = (aggregate.group(1) or "any").replace("product", "any")
                field = "water" if aggregate.group(3) else ("weight" if aggregate.group(2) == "heaviest" else "price")
                return call("query_products", field=field, kind=kind)
            if aggregate.group(3):
                return answer(str(sum(str(v).lower() == aggregate.group(3) for _, v in table)))
            return answer(table[0][0] if aggregate.group(2) == "heaviest" else table[-1][0])

        # rule 3: self-correction of the product name
        named = PRODUCT.search(question)
        product = named.group(0) if named else None
        resolved = question
        listed = next((out for name, _, out in history if name == "list_products"), None)
        if product is None:
            words = re.findall(r"\b([A-Z][a-z]+) (phone|tablet|watch|earbuds|camera|speaker)\b", question)
            if words and self.policy.self_correct:
                guess = " ".join(words[0])
                if listed is None:
                    if searches == 0:
                        return call("search_docs", query=question)
                    return call("list_products")
                match = difflib.get_close_matches(guess, listed, n=1, cutoff=0.6)
                if match:
                    product, resolved = match[0], question.replace(guess, match[0])
                    if searches < 2:
                        return call("search_docs", query=resolved)

        if searches == 0:                                                   # rule 2
            return call("search_docs", query=question)
        if searches == 1 and rng.random() < self.policy.early_stop:        # rule 6
            return answer(self._read(resolved, passages))

        if searches < self.policy.max_searches and product:
            # rule 4: a second hop
            if "same charger as" in lowered:
                partner = next((m.group(1) for p in passages if p["source"].lower().startswith(product.lower())
                                for m in [PARTNER.search(p["text"])] if m), None)
                if partner:
                    resolved = re.sub(r"the product that uses the same charger as the [A-Z]\w+ \w+", f"the {partner}", question)
                    if not any(p["source"].lower().startswith(partner.lower()) and self._has_fact(resolved, p) for p in passages):
                        return call("search_docs", query=resolved)
            # rule 5: comparisons
            if "heavier" in lowered:
                for name in [m.group(0) for m in PRODUCT.finditer(question)]:
                    if not any(p["source"].lower().startswith(name.lower()) and "weight" in p["text"].lower() for p in passages):
                        return call("search_docs", query=f"what is the weight of the {name}")
        return answer(self._read(resolved, passages))                       # rule 7

    @staticmethod
    def _has_fact(question: str, passage: dict) -> bool:
        attribute = attribute_of(question)
        return bool(attribute and ATTRIBUTES[attribute][1].search(passage["text"]))

    def _read(self, question: str, passages: list[dict]) -> str:
        unique = list({p["source"]: p for p in passages}.values())
        prompt = rag_prompt(question, [(p["source"], p["text"]) for p in unique], INSTRUCTIONS)
        return self.reader.complete([{"role": "user", "content": prompt}]).text


SYSTEM = ("You answer questions about Example Devices products using the tools. Search before answering; search "
          "again if the results reveal what the question is really about. Use query_products for questions about "
          "all products. If a product name finds nothing, check list_products. Cite sources. If the guides do not "
          "contain the answer, say you don't know.")


# --- Questions -------------------------------------------------------------------------------------------------------------

def misspell(name: str) -> str:
    """Swap two middle letters of the brand: 'Nova phone' -> 'Nvoa phone'."""
    brand, kind = name.split(" ", 1)
    return f"{brand[0]}{brand[2]}{brand[1]}{brand[3:]} {kind}"


def hard_questions(docset) -> list[Question]:
    """The 142 questions, plus 20 single-fact questions with a misspelled product and 16 aggregate questions."""
    out = list(docset.questions)
    for q in [q for q in docset.questions if q.kind == "single"][:20]:
        product = PRODUCT.search(q.text).group(0)
        out.append(Question(q.id + "-typo", q.text.replace(product, misspell(product)), q.answer, "typo", q.support))
    guides = list(docset.guides.values())
    for kind in sorted({g.product.split()[-1] for g in guides}):
        group = [g for g in guides if g.product.endswith(kind)]
        out.append(Question(f"agg-{kind}-h", f"which {kind} is the heaviest", max(group, key=lambda g: g.facts["weight"]).product, "aggregate", ()))
        out.append(Question(f"agg-{kind}-c", f"which {kind} is the cheapest", min(group, key=lambda g: g.facts["price"]).product, "aggregate", ()))
    out.append(Question("agg-all-h", "which product is the heaviest of all", max(guides, key=lambda g: g.facts["weight"]).product, "aggregate", ()))
    out.append(Question("agg-all-c", "which product is the cheapest of all", min(guides, key=lambda g: g.facts["price"]).product, "aggregate", ()))
    for rating in ("IP67", "IP68"):
        out.append(Question(f"agg-{rating}", f"how many products have a water resistance of {rating}",
                            str(sum(g.facts["water"] == rating for g in guides)), "aggregate", ()))
    return out


# --- Pipelines and evaluation ------------------------------------------------------------------------------------------------

def single_shot(question: str, toolbox: Toolbox, llm, k: int = 5) -> tuple[str, int, int]:
    """Returns (reply, retrievals or tool calls, model calls)."""
    chunks = toolbox.retriever.search(question, k)
    for c in chunks:
        toolbox.seen[c.id] = c
    prompt = rag_prompt(question, [(c.label, c.text) for c in chunks], INSTRUCTIONS)
    return llm.complete([{"role": "user", "content": prompt}]).text, 1, 1


def agentic(question: str, toolbox: Toolbox, agent, max_steps: int = 8) -> tuple[str, int, int]:
    result = run_tool_loop(agent, SYSTEM, question, toolbox.tools(), max_steps=max_steps)
    return result.answer, result.tool_calls, result.steps


KINDS = ("single", "multi", "compare", "unanswerable", "typo", "aggregate")


def evaluate(questions, pipeline, toolbox: Toolbox) -> dict[str, dict[str, float]]:
    rows: dict[str, list[tuple[float, float | None, int, int]]] = {}
    for q in questions:
        toolbox.reset()
        reply, calls, steps = pipeline(q.text)
        recall = supports_found(q, list(toolbox.seen.values())) if q.support else None
        for key in (q.kind, "all"):
            rows.setdefault(key, []).append((float(answer_correct(reply, q.answer)), recall, calls, steps))
    out = {}
    for key, values in rows.items():
        recalls = [v[1] for v in values if v[1] is not None]
        out[key] = {"accuracy": sum(v[0] for v in values) / len(values),
                    "recall": sum(recalls) / len(recalls) if recalls else float("nan"),
                    "calls": sum(v[2] for v in values) / len(values), "steps": sum(v[3] for v in values) / len(values)}
    return out


if __name__ == "__main__":
    docset = load_docset()
    toolbox, llm = Toolbox(docset, Retriever(guide_chunks(docset))), SimReader()
    questions = hard_questions(docset)
    print(f"{len(questions)} questions: " + ", ".join(f"{k} {sum(q.kind == k for q in questions)}" for k in KINDS))

    q = next(q for q in questions if q.kind == "multi")
    trace = run_tool_loop(SimRAGAgent(), SYSTEM, q.text, toolbox.tools())
    print(f"\na trace: {q.text!r}")
    for m in trace.messages[1:]:
        for b in m["content"]:
            if b["type"] == "tool_use":
                print(f"   call   {b['name']}({json.dumps(b['input'])})")
            elif b["type"] == "tool_result":
                print(f"   result {[r['source'] for r in json.loads(b['content'])] if b['content'].startswith('[{') else b['content'][:60]}")
            elif b["type"] == "text":
                print(f"   answer {b['text']}")

    configs = {"single-shot, k=5": lambda text: single_shot(text, toolbox, llm),
               "single-shot, k=10": lambda text: single_shot(text, toolbox, llm, 10),
               "agent, search only": lambda text: agentic(text, toolbox, SimRAGAgent(Policy(self_correct=False, use_table=False))),
               "agent, all tools": lambda text: agentic(text, toolbox, SimRAGAgent()),
               "agent, never stops early": lambda text: agentic(text, toolbox, SimRAGAgent(Policy(early_stop=0.0)))}
    print(f"\n{'pipeline':26} " + " ".join(f"{k:>12}" for k in ("all",) + KINDS) + f" {'tools':>6} {'model':>6} {'recall':>7}")
    for label, pipeline in configs.items():
        r = evaluate(questions, pipeline, toolbox)
        print(f"{label:26} " + " ".join(f"{r[k]['accuracy']:>12.2f}" for k in ("all",) + KINDS)
              + f" {r['all']['calls']:>6.2f} {r['all']['steps']:>6.2f} {r['all']['recall']:>7.2f}")
