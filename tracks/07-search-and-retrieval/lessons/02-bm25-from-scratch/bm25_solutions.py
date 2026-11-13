"""Solutions to the coding exercises for lesson 7.2."""
from __future__ import annotations

from bm25 import BM25Index, tokenize


def explain(index: BM25Index, query: str, doc_id: str) -> dict[str, float]:
    """Exercise 1: per-term score breakdown. The values sum to index.score()."""
    breakdown: dict[str, float] = {}
    for term in tokenize(query):
        breakdown[term] = breakdown.get(term, 0.0) + index.term_score(term, doc_id)
    return breakdown


class MutableBM25Index(BM25Index):
    """Exercise 2: an index that supports deleting documents."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        super().__init__(k1, b)
        # Remember each document's terms so remove() does not scan every posting list.
        self._doc_terms: dict[str, list[str]] = {}

    def add(self, doc_id: str, text: str) -> None:
        super().add(doc_id, text)
        self._doc_terms[doc_id] = sorted(set(tokenize(text)))

    def remove(self, doc_id: str) -> None:
        if doc_id not in self.doc_len:
            raise KeyError(doc_id)
        for term in self._doc_terms.pop(doc_id):
            del self.postings[term][doc_id]
            if not self.postings[term]:
                del self.postings[term]  # keep document frequency honest
        self.total_len -= self.doc_len.pop(doc_id)


def reciprocal_rank(results: list[str], relevant: set[str]) -> float:
    """Exercise 4: 1 / rank of the first relevant result, or 0 if there is none."""
    for rank, doc_id in enumerate(results, start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0
