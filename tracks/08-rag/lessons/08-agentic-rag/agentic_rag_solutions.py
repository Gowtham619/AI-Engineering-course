"""Solutions for lesson 8.8.

    uv run python tracks/08-rag/lessons/08-agentic-rag/agentic_rag_solutions.py
"""
from __future__ import annotations

from aicourse.docset import load_docset
from aicourse.rag import Retriever, guide_chunks
from aicourse.reader import PRODUCT
from agentic_rag import Policy, SimRAGAgent, Toolbox, agentic, evaluate, hard_questions


# 1. A search budget -----------------------------------------------------------------------------------------------------

def budget_sweep(questions, toolbox, budgets=(1, 2, 3, 4)) -> list[tuple[int, float, float]]:
    rows = []
    for budget in budgets:
        r = evaluate(questions, lambda text: agentic(text, toolbox, SimRAGAgent(Policy(max_searches=budget, early_stop=0.0))), toolbox)
        rows.append((budget, r["all"]["accuracy"], r["all"]["calls"]))
    return rows


# 2. Prune the gathered context before answering ---------------------------------------------------------------------------

class PruningAgent(SimRAGAgent):
    """Before answering, keep only passages about the products the resolved question names: an agent's context
    grows with every search, and past 8 sources the reader starts to overlook the middle ones."""

    def _read(self, question: str, passages: list[dict]) -> str:
        names = [m.group(0).lower() for m in PRODUCT.finditer(question)]
        kept = [p for p in passages if any(p["source"].lower().startswith(n) for n in names)] or passages
        return super()._read(question, kept)


if __name__ == "__main__":
    docset = load_docset()
    toolbox = Toolbox(docset, Retriever(guide_chunks(docset)))
    questions = hard_questions(docset)
    print("search budget: accuracy, tool calls per question")
    for budget, accuracy, calls in budget_sweep(questions, toolbox):
        print(f"  at most {budget} searches: {accuracy:.3f}  {calls:.2f}")
    for label, agent in (("agent", SimRAGAgent(Policy(early_stop=0.0))), ("agent with pruning", PruningAgent(Policy(early_stop=0.0)))):
        r = evaluate(questions, lambda text: agentic(text, toolbox, agent), toolbox)
        print(f"{label:20} all {r['all']['accuracy']:.3f}, compare {r['compare']['accuracy']:.2f}, multi {r['multi']['accuracy']:.2f}")
