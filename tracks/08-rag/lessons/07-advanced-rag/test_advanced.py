import pytest

from aicourse.docset import load_docset
from aicourse.rag import Retriever, evaluate_rag, guide_chunks
from aicourse.reader import SimReader, answer_correct
from advanced import (ParentChildRetriever, aggregate_questions, build_graph, extract_table, graph_run, guide_children,
                      rag_aggregate, read, sentence_children, whole_guides)

DS = load_docset()
SECTIONS = guide_chunks(DS)


def test_children_point_to_parents():
    kids = sentence_children(SECTIONS[:7])
    assert len(kids) > 7 and all(k.metadata["parent"] in {s.id for s in SECTIONS[:7]} for k in kids)
    guides = whole_guides(SECTIONS)
    assert len(guides) == 30 and all(len(g.metadata["sections"]) == 7 for g in guides)
    assert {k.metadata["parent"] for k in guide_children(guides, SECTIONS)} == {g.id for g in guides}


def test_parent_child_returns_distinct_parents():
    r = ParentChildRetriever(SECTIONS)
    out = r.search("how long does the battery of the Nova phone last", 3)
    assert len(out) == len({c.id for c in out}) == 3 and out[0].section == "Battery and charging"


def test_graph_is_symmetric_and_complete():
    graph = build_graph(SECTIONS)
    for g in DS.guides.values():
        if g.charger_partner:
            assert graph[g.product]["shares charger with"] == {g.charger_partner}


def test_graph_resolves_multi_hop():
    llm, flat = SimReader(), Retriever(SECTIONS)
    multi = [q for q in DS.questions if q.kind == "multi"]
    graph = build_graph(SECTIONS)
    via = evaluate_rag(multi, lambda q: graph_run(q.text, graph, flat, llm))
    base = evaluate_rag(multi, lambda q: (read(q.text, flat.search(q.text, 3), llm), flat.search(q.text, 3)))
    assert via["multi"]["accuracy"] > base["multi"]["accuracy"] + 0.5


def test_table_answers_aggregates_rag_cannot():
    table = extract_table(SECTIONS)
    assert len(table) == 30 and all(len(r) == 6 for r in table.values())
    questions = aggregate_questions(DS)
    assert all(answer_correct(query(table), gold) for _, gold, query in questions)
    flat, llm = Retriever(SECTIONS), SimReader()
    hard = [(q, gold) for q, gold, _ in questions if "of all" in q or q.startswith("how many")]
    assert sum(answer_correct(rag_aggregate(q, flat, llm, 5), gold) for q, gold in hard) < len(hard)
