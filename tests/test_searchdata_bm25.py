from aicourse.bm25 import BM25, simple_analyzer
from aicourse.searchdata import load_benchmark


def test_bm25_ranks_and_breaks_ties_deterministically():
    index = BM25().add_all({"a": "cat sat on the mat today", "b": "cat cat sat", "c": "dog"})
    assert [d for d, _ in index.search("cat")] == ["b", "a"]          # more matches and shorter
    short = BM25().add_all({"a": "cat sat", "b": "cat cat sat on the mat"})
    assert short.search("cat")[0][0] == "a"                            # length normalization outweighs the extra match
    tied = BM25().add_all({"y": "same text", "x": "same text"})
    assert [d for d, _ in tied.search("same")] == ["x", "y"]
    assert index.search("nothing") == [] and len(index) == 3


def test_bm25_fields_weight_title_terms():
    docs = {"t": {"title": "battery", "body": "other words here"}, "b": {"title": "other", "body": "battery words here"}}
    index = BM25(field_weights={"title": 3.0, "body": 1.0}).add_all(docs)
    assert index.search("battery")[0][0] == "t"


def test_bm25_rejects_duplicates_and_uses_its_analyzer():
    index = BM25(analyzer=lambda s: [w.rstrip("s") for w in simple_analyzer(s)]).add_all({"a": "costs"})
    assert index.search("cost")[0][0] == "a"
    try:
        index.add("a", "again")
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate id accepted")


def test_benchmark_queries_are_split_by_product():
    bench = load_benchmark()
    for split, queries in bench.queries.items():
        assert queries and all(bench.query_types[q] in ("keyword", "paraphrase", "code") for q, _ in queries)
    assert bench.query_text(bench.queries["test"][0][0]) == bench.queries["test"][0][1]
    assert len(bench.docs) == 810
