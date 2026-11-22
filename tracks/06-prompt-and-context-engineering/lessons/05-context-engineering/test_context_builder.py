import pytest

from aicourse.llm import estimate_tokens
from context_builder import (Doc, Ranker, compress, conversation_requests, edges_first, evaluate, make_corpus, pack,
                             render_context, simulate_cache)


@pytest.fixture(scope="module")
def corpus():
    return make_corpus()


def test_corpus_has_one_answerable_fact_per_question(corpus):
    docs, questions = corpus
    assert len(docs) == len(questions) == 50 and make_corpus() == corpus
    by_id = {d.id: d for d in docs}
    for q in questions:
        assert q.answer in by_id[q.doc_id].text


def test_ranker_puts_the_right_article_first_most_of_the_time(corpus):
    docs, questions = corpus
    ranker = Ranker(docs)
    top1 = sum(ranker.rank(q.text)[0].id == q.doc_id for q in questions) / len(questions)
    top10 = sum(q.doc_id in [d.id for d in ranker.rank(q.text)[:10]] for q in questions) / len(questions)
    assert top1 > 0.6 and top10 == 1.0


def test_pack_respects_the_budget_and_never_splits(corpus):
    docs, _ = corpus
    chosen = pack(docs, 500)
    assert estimate_tokens(render_context(chosen)) <= 500 + 5 * len(chosen)
    assert chosen == docs[:len(chosen)] and pack(docs, 10) == []


def test_compress_keeps_the_fact_and_shrinks(corpus):
    docs, questions = corpus
    for q in questions:
        doc = next(d for d in docs if d.id == q.doc_id)
        small = compress(doc, q.text)
        assert q.answer in small.text and len(small.text) < len(doc.text)
    assert compress(Doc("x", "t", "Nothing relevant here."), "zzz").text == "Nothing relevant here."


def test_edges_first():
    assert edges_first(list(range(1, 7))) == [1, 3, 5, 6, 4, 2]
    assert edges_first([1]) == [1] and edges_first([]) == []


def test_strategies(corpus):
    docs, questions = corpus
    scores = {s: evaluate(s, docs, questions, 1500) for s in
              ("everything", "first that fit", "ranked, packed", "ranked, top 3", "ranked, top 3, compressed")}
    assert scores["everything"].contains_answer == 1.0 == scores["ranked, packed"].contains_answer
    assert scores["first that fit"].contains_answer < 0.5
    assert scores["ranked, packed"].mean_tokens < 0.35 * scores["everything"].mean_tokens
    assert scores["ranked, top 3, compressed"].contains_answer == scores["ranked, top 3"].contains_answer
    assert scores["ranked, top 3, compressed"].mean_tokens < 0.5 * scores["ranked, top 3"].mean_tokens
    with pytest.raises(ValueError):
        evaluate("magic", docs, questions, 100)


def test_cache_is_a_prefix_match():
    big = "word " * 2000
    same = simulate_cache([[big, "q1"], [big, "q2"], [big, "q3"]])
    assert same.cached_tokens == 2 * estimate_tokens(big) and same.cost < 0.5
    changed = simulate_cache([["a " + big, "q"], ["b " + big, "q"]])
    assert changed.cached_tokens == 0 and changed.cost == pytest.approx(1.25)
    tiny = simulate_cache([["short", "q"], ["short", "q"]])
    assert tiny.cached_tokens == 0 and tiny.cost == pytest.approx(1.0)        # below the minimum: not cached


def test_where_the_timestamp_goes_decides_the_hit_rate():
    system, documents = "rules " * 1500, "docs " * 3000
    asks = [f"question {i}" for i in range(6)]
    top, middle, end = (simulate_cache(conversation_requests(system, documents, asks, where)).hit_rate
                        for where in ("top", "middle", "end"))
    assert top == 0 < middle < end
    assert conversation_requests(system, documents, asks)[2][-1].startswith("Current time")
