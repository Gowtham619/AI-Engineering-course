import math

import pytest

from bm25 import BM25Index, tokenize

DOCS = {
    "d1": "The cat sat on the mat.",
    "d2": "The dog chased the cat around the garden, and the cat escaped.",
    "d3": "Dogs and cats are popular pets.",
}


@pytest.fixture
def index():
    idx = BM25Index()
    for doc_id, text in DOCS.items():
        idx.add(doc_id, text)
    return idx


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("The cat, the MAT!") == ["the", "cat", "the", "mat"]


def test_index_statistics(index):
    assert len(index) == 3
    assert index.doc_len == {"d1": 6, "d2": 12, "d3": 6}
    assert index.avg_doc_len == 8
    assert index.postings["cat"] == {"d1": 1, "d2": 2}


def test_idf_is_higher_for_rarer_terms(index):
    assert index.idf("mat") > index.idf("cat") > 0
    assert index.idf("mat") == pytest.approx(math.log(1 + 2.5 / 1.5))


def test_term_score_matches_hand_calculation(index):
    # "cat" in d1: tf=1, doc length 6, average 8, n=2 of N=3 documents.
    idf = math.log(1 + 1.5 / 2.5)
    norm = 1 - 0.75 + 0.75 * 6 / 8
    expected = idf * 1 * 2.2 / (1 + 1.2 * norm)
    assert index.term_score("cat", "d1") == pytest.approx(expected)


def test_search_ranks_document_matching_both_terms_first(index):
    results = index.search("cat mat")
    assert [doc_id for doc_id, _ in results] == ["d1", "d2"]
    assert results[0][1] > results[1][1]


def test_search_scores_agree_with_score(index):
    for doc_id, s in index.search("the cat"):
        assert s == pytest.approx(index.score("the cat", doc_id))


def test_term_frequency_saturates():
    idx = BM25Index(b=0)  # switch off length normalization to isolate tf
    idx.add("one", "cat")
    idx.add("two", "cat cat")
    idx.add("ten", "cat " * 10)
    idx.add("other", "dog")
    one, two, ten = (idx.score("cat", d) for d in ("one", "two", "ten"))
    assert one < two < ten
    assert two - one > (ten - two) / 8  # each extra occurrence adds less
    assert ten < idx.idf("cat") * (idx.k1 + 1)  # and the score is bounded


def test_longer_document_scores_lower_for_same_tf():
    idx = BM25Index()
    idx.add("short", "cat nap")
    idx.add("long", "cat " + "filler " * 20)
    assert idx.score("cat", "short") > idx.score("cat", "long")


def test_unknown_terms_and_empty_queries(index):
    assert index.search("zebra") == []
    assert index.search("") == []
    assert index.score("zebra", "d1") == 0


def test_k_limits_results(index):
    assert len(index.search("the", k=1)) == 1


def test_duplicate_doc_id_is_rejected(index):
    with pytest.raises(ValueError):
        index.add("d1", "again")
