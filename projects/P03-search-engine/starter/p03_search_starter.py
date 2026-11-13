"""P03 starter: keyword search with ranking, plus autocomplete.

Copy this file into your own repository as p03_search.py and fill in the TODOs.
The brief is in ../README.md.

    uv run python p03_search.py
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from aicourse.corpus import generate_corpus

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def most_common_terms(documents: Iterable[str], n: int) -> frozenset[str]:
    """TODO: the n most frequent terms in the corpus, to use as stop words."""
    raise NotImplementedError


class SearchEngine:
    def __init__(self, stop_words: frozenset[str] = frozenset()) -> None:
        self.stop_words = stop_words
        self.documents: list[str] = []
        # TODO: choose your index structures. What does ranking need to know
        # about each (term, document) pair? What does autocomplete need?

    def add(self, text: str) -> int:
        """TODO: index one document and return its ID."""
        raise NotImplementedError

    def add_all(self, documents: Iterable[str]) -> None:
        for document in documents:
            self.add(document)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """TODO: the k best documents containing every query term, best first,
        as (doc_id, score). Rank with BM25 (lesson 7.2 has the formula).

        Think about cost: which posting list should you walk, and how do you
        check the others without scanning them? How do you keep only the best k?
        """
        raise NotImplementedError

    def suggest(self, prefix: str, k: int = 5) -> list[str]:
        """TODO: completions for the last word being typed, most frequent first.
        "vector se" should suggest "vector search"."""
        raise NotImplementedError


def benchmark(n_docs: int = 100_000, n_queries: int = 300) -> dict[str, float]:
    """TODO: build an index over generate_corpus(n_docs) and report the build
    time and the median, 95th percentile and maximum latency of search and
    suggest, in milliseconds."""
    documents = generate_corpus(n_docs)
    raise NotImplementedError


if __name__ == "__main__":
    for name, value in benchmark().items():
        print(f"{name:20} {value}")
