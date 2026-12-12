from aicourse.docset import load_docset
from aicourse.rag import Retriever, guide_chunks
from agentic_rag import Policy, Toolbox, agentic, evaluate, hard_questions
from agentic_rag_solutions import PruningAgent, budget_sweep


def test_budget_and_pruning():
    ds = load_docset()
    toolbox = Toolbox(ds, Retriever(guide_chunks(ds)))
    qs = hard_questions(ds)
    rows = budget_sweep(qs, toolbox, budgets=(1, 3))
    assert rows[1][1] > rows[0][1]
    r = evaluate([q for q in qs if q.kind == "compare"], lambda t: agentic(t, toolbox, PruningAgent(Policy(early_stop=0.0))), toolbox)
    assert r["compare"]["accuracy"] == 1.0
