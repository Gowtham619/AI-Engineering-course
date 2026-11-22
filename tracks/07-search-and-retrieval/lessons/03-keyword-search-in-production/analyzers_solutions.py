"""Solutions for lesson 7.3.

    uv run python tracks/07-search-and-retrieval/lessons/03-keyword-search-in-production/analyzers_solutions.py
"""
from __future__ import annotations

from aicourse.bm25 import BM25
from aicourse.searchdata import load_benchmark
from analyzers import CONFIGS, add_synonyms, evaluate_run, make_analyzer, stem, tokens, without_stopwords


# 1. Synonyms at query time, at index time, or both -------------------------------------------------------------------

def synonym_placement(bench, queries) -> dict[str, float]:
    """The same synonym rules applied to documents only, to queries only, or to both. The topic term only
    matches if it is on both sides, so one-sided expansion has to expand a phrase into all its alternatives."""
    base = make_analyzer(stopwords=True, stemming=True, codes=True)

    def expand_to_all(text: str) -> list[str]:
        from aicourse.searchdata import TOPICS
        terms = base(text)
        extra = []
        for topic, (phrases, _) in TOPICS.items():
            if "topic_" + topic in add_synonyms(terms):
                extra += [stem(w) for p in phrases for w in without_stopwords(tokens(p))]
        return terms + extra

    def both(text: str) -> list[str]:
        return add_synonyms(base(text))

    results = {}
    for label, doc_analyzer, query_analyzer in (("none", base, base), ("query-time, expand to all phrasings", base, expand_to_all),
                                                ("index-time, expand to all phrasings", expand_to_all, base),
                                                ("both, map to one topic term", both, both)):
        index = BM25(analyzer=doc_analyzer).add_all(bench.docs)
        index.analyzer = query_analyzer
        results[label] = evaluate_run(bench, queries, index.run(queries))["all"]
    return results


# 2. When stop words hurt ---------------------------------------------------------------------------------------------

def empty_after_stopwords(queries: list[str]) -> list[str]:
    """Queries that disappear entirely once stop words are removed."""
    return [q for q in queries if not without_stopwords(tokens(q))]


if __name__ == "__main__":
    bench = load_benchmark()
    dev = bench.queries["dev"]
    print("synonym placement (nDCG@10 on dev):")
    for label, score in synonym_placement(bench, dev).items():
        print(f"  {label:38} {score:.3f}")
    print("\nqueries that vanish without stop words:", empty_after_stopwords(["to be or not to be", "the who", "it",
                                                                            "where is my order", "how do i"]))
    print("analyzer of the best configuration:", make_analyzer(**CONFIGS["+ synonyms"])("What is the charge duration of the LU-7064?"))
