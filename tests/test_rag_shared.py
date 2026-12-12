from aicourse.docset import load_docset
from aicourse.rag import INSTRUCTIONS, Chunk, Retriever, answer, evaluate_rag, section_chunks
from aicourse.reader import SimReader


def test_contextual_indexing_adds_the_label():
    c = Chunk("x", "d", "body text", "Nova phone user guide", "Warranty")
    chunks = [c, Chunk("y", "d", "other", "Other guide", "Reset")]
    assert Retriever(chunks, contextual=True).indexed_text(c).startswith("Nova phone user guide > Warranty")
    assert Retriever(chunks, contextual=False).indexed_text(c) == "body text"


def test_answer_closed_book_and_with_retrieval():
    ds = load_docset()
    g = next(iter(ds.guides.values()))
    retriever = Retriever(section_chunks(g.id, g.markdown()))
    reply, used = answer(f"how long is the warranty on the {g.product}", retriever, SimReader(), k=2)
    assert f"{g.facts['warranty']} months" in reply and len(used) == 2
    reply, used = answer("anything", None, SimReader())
    assert used == [] and "don't know" in INSTRUCTIONS


def test_evaluate_rag_reports_by_kind():
    ds = load_docset()
    result = evaluate_rag(ds.questions[:20], lambda q: ("I don't know: none", []))
    assert set(result) >= {"all"} and 0 <= result["all"]["accuracy"] <= 1
