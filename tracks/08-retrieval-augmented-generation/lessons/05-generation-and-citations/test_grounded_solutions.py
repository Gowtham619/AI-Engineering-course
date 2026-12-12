from aicourse.docset import load_docset
from aicourse.rag import Chunk, Retriever, guide_chunks
from aicourse.reader import SimReader
from grounded_solutions import evidence, guard_confusion


def test_evidence_quotes_the_supporting_sentence():
    chunks = [Chunk("a", "a", "Intro text. The Nova phone comes with a 24-month warranty. More.", "Nova phone user guide", "Warranty")]
    assert evidence("The warranty of the Nova phone is 24 months.", "what warranty does the Nova phone come with", chunks) == \
        '[1] "The Nova phone comes with a 24-month warranty."'


def test_grounded_is_not_correct():
    ds = load_docset()
    counts = guard_confusion(ds, Retriever(guide_chunks(ds)), SimReader())
    assert counts["multi"]["wrong, missed"] > 10          # wrong product's real value: grounded, still wrong
    assert counts["single"]["right, flagged"] <= 5
