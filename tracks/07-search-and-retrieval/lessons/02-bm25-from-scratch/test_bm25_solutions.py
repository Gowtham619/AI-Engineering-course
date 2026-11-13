import pytest

from bm25 import BM25Index
from bm25_solutions import MutableBM25Index, explain, reciprocal_rank
from test_bm25 import DOCS


def test_explain_sums_to_score():
    idx = BM25Index()
    for doc_id, text in DOCS.items():
        idx.add(doc_id, text)
    breakdown = explain(idx, "cat mat zebra", "d1")
    assert set(breakdown) == {"cat", "mat", "zebra"}
    assert breakdown["zebra"] == 0
    assert sum(breakdown.values()) == pytest.approx(idx.score("cat mat zebra", "d1"))


def test_remove_restores_previous_state():
    idx = MutableBM25Index()
    for doc_id, text in DOCS.items():
        idx.add(doc_id, text)
    before = idx.search("cat mat")
    idx.add("d4", "A mat for the cat and a mat for the dog.")
    assert idx.search("cat mat") != before
    idx.remove("d4")
    after = idx.search("cat mat")
    assert [d for d, _ in after] == [d for d, _ in before]
    assert [s for _, s in after] == pytest.approx([s for _, s in before])
    assert len(idx) == 3 and idx.avg_doc_len == 8


def test_remove_drops_empty_posting_lists():
    idx = MutableBM25Index()
    idx.add("a", "unique words")
    idx.add("b", "other words")
    idx.remove("a")
    assert "unique" not in idx.postings
    with pytest.raises(KeyError):
        idx.remove("a")


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "z"], {"y"}) == 0.5
    assert reciprocal_rank(["x"], {"q"}) == 0
