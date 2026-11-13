import math
from collections import Counter

import pytest

from aicourse.corpus import generate_corpus
from p03_search import SearchEngine, benchmark, most_common_terms, tokenize

DOCS = [
    "The quick brown fox jumps over the lazy dog.",        # 0
    "A quick guide to vector search and vector indexes.",  # 1
    "Brown bears eat fish. Brown bears sleep in winter.",  # 2
    "Search engines rank documents with an inverted index.",  # 3
    "Vector databases store embeddings for semantic search.",  # 4
]


@pytest.fixture
def engine():
    e = SearchEngine(stop_words=frozenset({"the", "a", "an", "to", "and", "in", "for", "with"}))
    e.add_all(DOCS)
    return e


def ids(results):
    return [doc_id for doc_id, _ in results]


# --- search ---------------------------------------------------------------------------

def test_search_requires_every_term(engine):
    assert sorted(ids(engine.search("vector search"))) == [1, 4]
    assert ids(engine.search("quick brown")) == [0]
    assert engine.search("quick embeddings") == []


def test_ranking_prefers_higher_term_frequency_and_rarer_terms(engine):
    # "vector" appears twice in document 1 and once in document 4.
    assert ids(engine.search("vector")) == [1, 4]
    # "brown" twice in document 2, once in document 0.
    assert ids(engine.search("brown")) == [2, 0]
    scores = [score for _, score in engine.search("brown")]
    assert scores == sorted(scores, reverse=True) and scores[0] > scores[1] > 0


def test_stop_words_and_unknown_terms(engine):
    assert ids(engine.search("the quick")) == ids(engine.search("quick"))  # "the" is ignored
    assert engine.search("the and a") == []       # nothing left to search for
    assert engine.search("zebra") == [] and engine.search("") == []
    assert ids(engine.search("QUICK!!")) == ids(engine.search("quick"))    # case, punctuation


def test_repeated_query_terms_do_not_change_results(engine):
    assert engine.search("vector vector search") == engine.search("vector search")


def test_k_limits_results_and_ties_go_to_lower_ids():
    e = SearchEngine()
    e.add_all(["same words here"] * 5)
    assert ids(e.search("same", k=3)) == [0, 1, 2]


def brute_force(documents, stop_words, query, k, k1=1.2, b=0.75):
    """An independent, slow implementation to check the engine against."""
    docs = [[t for t in tokenize(d) if t not in stop_words] for d in documents]
    terms = list(dict.fromkeys(t for t in tokenize(query) if t not in stop_words))
    average = sum(map(len, docs)) / len(docs)
    scored = []
    for doc_id, words in enumerate(docs):
        counts = Counter(words)
        if not terms or any(term not in counts for term in terms):
            continue
        score = 0.0
        for term in terms:
            n = sum(1 for other in docs if term in other)
            idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
            norm = 1 - b + b * len(words) / average
            score += idf * counts[term] * (k1 + 1) / (counts[term] + k1 * norm)
        scored.append((-score, doc_id))
    return [(doc_id, -negative) for negative, doc_id in sorted(scored)[:k]]


def test_engine_matches_brute_force_on_a_generated_corpus():
    documents = generate_corpus(400, seed=3)
    stop_words = most_common_terms(documents, 10)
    engine = SearchEngine(stop_words=stop_words)
    engine.add_all(documents)
    checked = 0
    for document in documents[::20]:
        words = [w for w in tokenize(document) if w not in stop_words]
        for query in (words[0], " ".join(words[:2])):
            expected = brute_force(documents, stop_words, query, k=5)
            found = engine.search(query, k=5)
            assert ids(found) == [doc_id for doc_id, _ in expected]
            assert [s for _, s in found] == pytest.approx([s for _, s in expected])
            checked += 1
    assert checked == 40


# --- suggestions ------------------------------------------------------------------------

def test_suggest_ranks_by_document_frequency(engine):
    # "search" is in 3 documents, "semantic", "sleep" and "store" in 1 each.
    assert engine.suggest("s") == ["search", "semantic", "sleep", "store"]
    assert engine.suggest("se") == ["search", "semantic"]
    assert engine.suggest("vec") == ["vector"]


def test_suggest_completes_the_last_word_of_a_query(engine):
    assert engine.suggest("vector se") == ["vector search", "vector semantic"]
    assert engine.suggest("Vector SE", k=1) == ["vector search"]


def test_suggest_edge_cases(engine):
    assert engine.suggest("zz") == [] and engine.suggest("") == []
    assert engine.suggest("vector ") == []          # nothing typed for the next word yet
    assert "the" not in engine.suggest("t")         # stop words are not suggested


def test_suggestions_update_after_adding_documents(engine):
    assert engine.suggest("zeb") == []
    engine.add("Zebras are striped.")
    assert engine.suggest("zeb") == ["zebras"]


# --- helpers and benchmark ----------------------------------------------------------------

def test_most_common_terms():
    assert most_common_terms(["a b a", "a c b"], 2) == frozenset({"a", "b"})


def test_benchmark_runs_and_is_fast_on_a_small_corpus():
    result = benchmark(n_docs=3_000, n_queries=60)
    assert result["documents"] == 3_000
    # A deliberately loose bound: timing varies between machines.
    assert result["search_median_ms"] < 20 and result["suggest_median_ms"] < 5
