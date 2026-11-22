from aicourse.searchdata import load_benchmark
from analyzers_solutions import empty_after_stopwords, synonym_placement


def test_synonym_placement():
    bench = load_benchmark()
    results = synonym_placement(bench, bench.queries["dev"][:150])
    assert results["both, map to one topic term"] > results["none"]
    assert results["query-time, expand to all phrasings"] > results["none"]


def test_empty_after_stopwords():
    assert empty_after_stopwords(["to be or not to be", "battery life", "the who"]) == ["the who"]          # "not" is not a stop word
