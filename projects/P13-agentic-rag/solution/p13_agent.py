"""P13 reference solution: agentic RAG on top of P12, beating it on multi-hop questions in the same evaluation.

    python p13_agent.py                 # the comparison with P12
    python p13_agent.py ask "what is the price of the product that uses the same charger as the Vela speaker"

The agent loop and tools are real (aicourse.tooluse); its decisions come from AgentPolicy, a rule-based stand-in
for a model (AICOURSE_LLM=claude runs ClaudeToolModel instead, which costs money). Final answers come from the
simulated reader, through P12's citation check and groundedness guard.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "P12-documentation-qa" / "solution"))

from p12_docqa import INSTRUCTIONS, DocQA, _claims, split  # noqa: E402

from aicourse.docset import Question, load_docset  # noqa: E402
from aicourse.rag import grounded  # noqa: E402
from aicourse.reader import ATTRIBUTES, PARTNER, PRODUCT, answer_correct, attribute_of, citations, rag_prompt  # noqa: E402
from aicourse.tooluse import ClaudeToolModel, Tool, ToolCall, Turn, assistant_content, run_tool_loop, tool  # noqa: E402

SYSTEM = ("You answer questions about Example Devices products. Use search_docs before answering, and search again "
          "when results reveal what the question is really about (for example another product). Use query_products "
          "for questions about all products. If a product finds nothing, check list_products for the right name. "
          "Cite sources like [1]. If the guides do not contain the answer, say you don't know.")

FIELDS = {"weight": (r"weight of the .+? is (\d+) g", int), "price": (r"price of the .+? is \$(\d+)", int),
          "water": (r"water resistance of the .+? is (\w+)", str), "battery": (r"lasts about (\d+) hours", int),
          "warranty": (r"(\d+)-month warranty", int)}


# --- Tools over P12's index ---------------------------------------------------------------------------------------------

class Tools:
    def __init__(self, qa: DocQA, k: int = 3) -> None:
        self.qa, self.k, self.seen = qa, k, {}
        self.products = sorted({d.metadata["product"] for d in qa.documents})
        self.table: dict[str, dict] = defaultdict(dict)            # extracted from the parsed documents, not the facts
        for c in qa.chunks:
            row = self.table[c.metadata["product"]]
            row["kind"] = c.metadata["product"].split()[-1]
            for name, (pattern, cast) in FIELDS.items():
                m = re.search(pattern, c.text, re.IGNORECASE)
                if m:
                    row[name] = cast(m.group(1))

    def as_tools(self) -> list[Tool]:
        box = self

        @tool
        def search_docs(query: str) -> str:
            """Search the product guides; returns the 3 most relevant sections with their source names. Name the
            product in the query.

            Args:
                query: For example "warranty of the Nova phone".
            """
            found = box.qa.retriever.search(query, box.k)
            for c in found:
                box.seen[c.id] = c
            return json.dumps([{"source": c.label, "text": c.text} for c in found])

        @tool
        def list_products() -> str:
            """The exact names of all products. Use when a product name may be misspelled."""
            return json.dumps(box.products)

        @tool
        def query_products(field: Literal["weight", "price", "battery", "warranty", "water"],
                           kind: Literal["any", "phone", "tablet", "watch", "earbuds", "camera", "speaker"]) -> str:
            """All products (optionally of one kind) with one field, highest first. For heaviest, cheapest, how many.

            Args:
                field: The field.
                kind: A product kind, or "any".
            """
            rows = [(p, r[field]) for p, r in box.table.items() if field in r and (kind == "any" or r["kind"] == kind)]
            return json.dumps(sorted(rows, key=lambda row: str(row[1]).zfill(6), reverse=True))

        return [search_docs, list_products, query_products]


# --- The agent policy ------------------------------------------------------------------------------------------------------

class AgentPolicy:
    """A rule-based ToolModel standing in for a model: aggregates to the table; search; self-correct misspelled
    products through list_products; a second hop when a result names the charger partner; a search per product
    in comparisons; at most `max_searches`. The final answer is read from the passages about the products the
    resolved question names (context pruning), through P12's reader."""

    def __init__(self, llm, max_searches: int = 3) -> None:
        self.llm, self.max_searches = llm, max_searches

    def step(self, system: str, messages: list[dict], tools: list[Tool]) -> Turn:
        question = messages[0]["content"]
        calls = [b for m in messages if m["role"] == "assistant" for b in m["content"] if b["type"] == "tool_use"]
        results = {b["tool_use_id"]: b["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], list)
                   for b in m["content"]}
        history = [(c["name"], json.loads(results[c["id"]])) for c in calls if c["id"] in results]
        passages = [p for name, out in history if name == "search_docs" for p in out]
        searches = sum(name == "search_docs" for name, _ in history)
        lowered = question.lower()

        def call(name, **arguments):
            c = ToolCall(f"call_{len(calls)}", name, arguments)
            return Turn("", [c], "tool_use", assistant_content("", [c]))

        def answer(text):
            return Turn(text, [], "end_turn", assistant_content(text, []))

        agg = re.search(r"which (\w+) is the (heaviest|cheapest)|how many products have a water resistance of (\w+)", lowered)
        if agg:
            table = next((out for name, out in history if name == "query_products"), None)
            if table is None:
                field = "water" if agg.group(3) else ("weight" if agg.group(2) == "heaviest" else "price")
                return call("query_products", field=field, kind=(agg.group(1) or "any").replace("product", "any"))
            if agg.group(3):
                return answer(str(sum(str(v).lower() == agg.group(3) for _, v in table)))
            return answer(table[0][0] if agg.group(2) == "heaviest" else table[-1][0])

        named = PRODUCT.search(question)
        product, resolved = (named.group(0) if named else None), question
        if product is None:
            guess = re.search(r"\b([A-Z][a-z]+ (?:phone|tablet|watch|earbuds|camera|speaker))\b", question)
            names = next((out for name, out in history if name == "list_products"), None)
            if guess:
                if searches == 0:
                    return call("search_docs", query=question)
                if names is None:
                    return call("list_products")
                match = difflib.get_close_matches(guess.group(1), names, n=1, cutoff=0.6)
                if match:
                    product, resolved = match[0], question.replace(guess.group(1), match[0])
                    if searches < 2:
                        return call("search_docs", query=resolved)
        if searches == 0:
            return call("search_docs", query=question)
        if searches < self.max_searches and product:
            if "same charger as" in lowered:
                partner = next((m.group(1) for p in passages if p["source"].lower().startswith(product.lower())
                                for m in [PARTNER.search(p["text"])] if m), None)
                if partner:
                    resolved = re.sub(r"the product that uses the same charger as the [A-Z]\w+ \w+", f"the {partner}", question)
                    attribute = attribute_of(resolved)
                    if not any(p["source"].lower().startswith(partner.lower()) and attribute and
                               ATTRIBUTES[attribute][1].search(p["text"]) for p in passages):
                        return call("search_docs", query=resolved)
            if "heavier" in lowered:
                for name in [m.group(0) for m in PRODUCT.finditer(question)]:
                    if not any(p["source"].lower().startswith(name.lower()) and "weight" in p["text"].lower() for p in passages):
                        return call("search_docs", query=f"what is the weight of the {name}")
        return answer(self.read(resolved, passages))

    def read(self, question: str, passages: list[dict]) -> str:
        unique = list({p["source"]: p for p in passages}.values())
        names = [m.group(0).lower() for m in PRODUCT.finditer(question)]
        kept = [p for p in unique if any(p["source"].lower().startswith(n) for n in names)] or unique
        prompt = rag_prompt(question, [(p["source"], p["text"]) for p in kept], INSTRUCTIONS)
        return self.llm.complete([{"role": "user", "content": prompt}]).text


# --- The system: the agent with P12's checks ---------------------------------------------------------------------------------

class AgenticQA:
    def __init__(self, qa: DocQA, max_steps: int = 8) -> None:
        self.qa, self.tools, self.max_steps = qa, Tools(qa), max_steps
        self.model = ClaudeToolModel() if os.environ.get("AICOURSE_LLM") == "claude" else AgentPolicy(qa.llm)

    def ask(self, question: str) -> dict:
        self.tools.seen = {}
        result = run_tool_loop(self.model, SYSTEM, question, self.tools.as_tools(), max_steps=self.max_steps)
        sources = list(self.tools.seen.values())
        text = result.answer or "I don't know: the agent stopped before answering."
        aggregate = not sources                                  # answered from the product table
        ok = aggregate or grounded(text, question, sources) or grounded(text, _resolved(text, question), sources)
        if not ok:
            text = "I don't know: the sources do not contain the answer."
        return {"text": text, "sources": sources, "tool calls": result.tool_calls, "model calls": result.steps,
                "grounded": ok, "stopped": result.stopped}


def _resolved(answer: str, question: str) -> str:
    """For a multi-hop answer the partner product is named in the answer, not the question."""
    named = PRODUCT.search(answer)
    return question if not named else re.sub(r"the product that uses the same charger as the [A-Z]\w+ \w+", f"the {named.group(0)}", question)


# --- Evaluation -----------------------------------------------------------------------------------------------------------

def extra_questions(docset) -> list[Question]:
    """Questions P12 was never asked to handle: misspelled products and aggregates over all products."""
    out = []
    for q in [q for q in docset.questions if q.kind == "single"][:20]:
        product = PRODUCT.search(q.text).group(0)
        brand, kind = product.split(" ", 1)
        out.append(Question(q.id + "-typo", q.text.replace(product, f"{brand[0]}{brand[2]}{brand[1]}{brand[3:]} {kind}"),
                            q.answer, "typo", q.support))
    guides = list(docset.guides.values())
    out.append(Question("agg-h", "which product is the heaviest of all", max(guides, key=lambda g: g.facts["weight"]).product, "aggregate", ()))
    out.append(Question("agg-c", "which product is the cheapest of all", min(guides, key=lambda g: g.facts["price"]).product, "aggregate", ()))
    for kind in sorted({g.product.split()[-1] for g in guides}):
        group = [g for g in guides if g.product.endswith(kind)]
        out.append(Question(f"agg-{kind}", f"which {kind} is the heaviest", max(group, key=lambda g: g.facts["weight"]).product, "aggregate", ()))
    for rating in ("IP67", "IP68"):
        out.append(Question(f"agg-{rating}", f"how many products have a water resistance of {rating}",
                            str(sum(g.facts["water"] == rating for g in guides)), "aggregate", ()))
    return out


def sign_test(a: list[bool], b: list[bool]) -> float:
    """Two-sided exact sign test on the questions where the two systems disagree."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(docset, k: int = 5, alpha: float = 0.3) -> dict:
    """P12 and the agent on the same questions: P12's test half plus the extra question types."""
    qa = DocQA(docset, k=k, alpha=alpha)
    agent = AgenticQA(qa)
    _, test = split(docset.questions)
    questions = test + extra_questions(docset)
    rows = []
    for q in questions:
        base = qa.ask(q.text)
        result = agent.ask(q.text)
        rows.append((q, answer_correct(base.text, q.answer), answer_correct(result["text"], q.answer), result))
    out = {"questions": len(questions), "by kind": {}}
    for kind in ("single", "multi", "compare", "unanswerable", "typo", "aggregate", "all"):
        subset = [r for r in rows if kind == "all" or r[0].kind == kind]
        p12, p13 = [r[1] for r in subset], [r[2] for r in subset]
        out["by kind"][kind] = {"n": len(subset), "P12": sum(p12) / len(subset), "P13": sum(p13) / len(subset),
                                "p": sign_test(p12, p13),
                                "tool calls": sum(r[3]["tool calls"] for r in subset) / len(subset),
                                "model calls": sum(r[3]["model calls"] for r in subset) / len(subset)}
    out["faithfulness"] = sum(r[3]["grounded"] for r in rows) / len(rows)
    out["step limit hit"] = sum(r[3]["stopped"] == "step_limit" for r in rows)
    return out


if __name__ == "__main__":
    docset = load_docset()
    if len(sys.argv) > 2 and sys.argv[1] == "ask":
        r = AgenticQA(DocQA(docset)).ask(" ".join(sys.argv[2:]))
        print(r["text"])
        print(f"  {r['tool calls']} tool calls, {r['model calls']} model calls; sources: {[c.label for c in r['sources']]}")
        sys.exit(0)
    result = compare(docset)
    print(f"P12 vs P13 on {result['questions']} questions (P12's test half plus misspelled and aggregate questions)\n")
    print(f"  {'kind':13} {'n':>4} {'P12':>6} {'P13':>6} {'p':>7} {'tool calls':>11} {'model calls':>12}")
    for kind, r in result["by kind"].items():
        print(f"  {kind:13} {r['n']:>4} {r['P12']:>6.2f} {r['P13']:>6.2f} {r['p']:>7.4f} {r['tool calls']:>11.2f} {r['model calls']:>12.2f}")
    print(f"\n  P13 faithfulness {result['faithfulness']:.3f}; step limit hit {result['step limit hit']} times")
    multi = result["by kind"]["multi"]
    print(f"\n  multi-hop: P12 {multi['P12']:.2f} -> P13 {multi['P13']:.2f}, p = {multi['p']:.4f}, "
          f"{'beats P12' if multi['P13'] > multi['P12'] and multi['p'] < 0.05 else 'does NOT significantly beat P12'}")
