import pytest

from aicourse.docset import load_docset
from aicourse.rag import Chunk, Retriever, guide_chunks
from aicourse.reader import SimReader
from grounded import (CITE, REFUSE, SAME, accuracy_by_kind, check_answer, claim_terms, guarded_answer, order_context,
                      position_sweep, repair_citations, run)

DS = load_docset()
CHUNKS = [Chunk("a", "a", "The Nova phone comes with a 24-month warranty.", "Nova phone user guide", "Warranty"),
          Chunk("b", "b", "A full charge of the Atlas watch lasts about 30 hours.", "Atlas watch user guide", "Battery")]


@pytest.fixture(scope="module")
def setup():
    return Retriever(guide_chunks(DS)), SimReader()


def test_claim_terms_are_what_the_answer_adds():
    assert claim_terms("The warranty of the Nova phone is 24 months. [1]", "what warranty does the Nova phone come with") == {"24", "month"}
    assert claim_terms("The Nova phone has a 1.4-inch screen.", "what screen size does the Nova phone have") >= {"1.4", "inch"}


def test_check_answer_citations_and_grounding():
    good = check_answer("The warranty of the Nova phone is 24 months. [1]", "what warranty does the Nova phone come with", CHUNKS)
    assert good.grounded and good.citations_ok and good.supporting == [1]
    wrong = check_answer("The warranty of the Nova phone is 24 months. [2]", "what warranty does the Nova phone come with", CHUNKS)
    assert wrong.grounded and not wrong.citations_ok
    assert repair_citations("The warranty of the Nova phone is 24 months. [2]", wrong).endswith("[1]")
    invented = check_answer("The Nova phone is available in black only.", "what colours is the Nova phone available in", CHUNKS)
    assert not invented.grounded and guarded_answer("x", invented).startswith("I don't know")
    assert check_answer("I don't know: the sources do not contain the answer.", "q", CHUNKS).grounded


def test_order_context_edges_puts_top_ranks_at_both_ends():
    assert order_context(list(range(1, 9)), "edges") == [1, 3, 5, 7, 8, 6, 4, 2]
    assert order_context([1, 2, 3], "reversed") == [3, 2, 1]


def test_instructions_matter(setup):
    retriever, llm = setup
    qs = [q for q in DS.questions if q.kind in ("single", "unanswerable")]
    none, both = accuracy_by_kind(run(qs, retriever, llm, 5, "")), accuracy_by_kind(run(qs, retriever, llm, 5, f"{REFUSE} {SAME}"))
    assert both["unanswerable"] > none["unanswerable"] + 0.3
    only_same = accuracy_by_kind(run(qs, retriever, llm, 5, SAME))
    assert only_same["unanswerable"] < none["unanswerable"]          # blocking distractors without a refusal path invents more


def test_lost_in_the_middle_shape(setup):
    retriever, llm = setup
    singles = [q for q in DS.questions if q.kind == "single"][:40]
    by_position = position_sweep(singles, retriever, llm)
    middle, edges = sum(by_position[4:8]) / 4, (by_position[0] + by_position[-1]) / 2
    assert edges > middle + 0.15
    ranked = accuracy_by_kind(run(singles, retriever, llm, 12, f"{CITE} {REFUSE} {SAME}", "ranked", shuffle_top=True))
    edged = accuracy_by_kind(run(singles, retriever, llm, 12, f"{CITE} {REFUSE} {SAME}", "edges", shuffle_top=True))
    assert edged["single"] > ranked["single"]
