import copy

import pytest

from aicourse.docset import load_docset
from aicourse.rag import Chunk, Retriever, answer, evaluate_rag, section_chunks, supports_found
from aicourse.reader import SimReader
from rag_basics import build_index, oracle_run, update_fact


@pytest.fixture(scope="module")
def setup():
    ds = load_docset()
    return ds, build_index(ds)


def test_section_chunks():
    g = next(iter(load_docset().guides.values()))
    chunks = section_chunks(g.id, g.markdown())
    assert [c.section for c in chunks] == [t for t, _ in g.sections()]
    assert chunks[1].label == f"{g.product} user guide > Specifications" and "| Weight |" in chunks[1].text


def test_retriever_finds_the_right_section(setup):
    ds, index = setup
    g = next(iter(ds.guides.values()))
    top = index.search(f"how long is the warranty on the {g.product}", 3)
    assert any(c.doc_id == g.id and c.section == "Warranty" for c in top)


def test_supports_found():
    q = next(q for q in load_docset().questions if q.kind == "multi")
    (a, sa), (b, sb) = q.support
    assert supports_found(q, [Chunk("x", a, "", "", sa)]) == 0.5
    assert supports_found(q, [Chunk("x", a, "", "", sa), Chunk("y", b, "", "", sb)]) == 1.0


def test_rag_beats_closed_book_and_more_context_helps_recall(setup):
    ds, index = setup
    llm = SimReader()
    closed = evaluate_rag(ds.questions, lambda q: answer(q.text, None, llm))
    top5 = evaluate_rag(ds.questions, lambda q: answer(q.text, index, llm, 5))
    top20 = evaluate_rag(ds.questions, lambda q: answer(q.text, index, llm, 20))
    assert closed["single"]["accuracy"] < 0.1 < 0.8 < top5["single"]["accuracy"]
    assert top20["all"]["recall"] > top5["all"]["recall"]
    oracle = evaluate_rag(ds.questions, oracle_run(ds, llm))
    assert oracle["multi"]["accuracy"] > top5["multi"]["accuracy"] + 0.3        # retrieval is the bottleneck


def test_reindexing_picks_up_a_changed_fact(setup):
    ds, index = setup
    g = next(g for g in ds.guides.values() if g.facts["warranty"] != 36)
    changed = copy.deepcopy(ds)
    update_fact(changed, g.id, "warranty", 36)
    q = f"how long is the warranty on the {g.product}"
    assert "36 months" not in answer(q, index, SimReader())[0]
    assert "36 months" in answer(q, build_index(changed), SimReader())[0]
    assert isinstance(Retriever, type)
