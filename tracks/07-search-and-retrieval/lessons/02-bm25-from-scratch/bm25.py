"""BM25 keyword search from scratch. Standard library only.

    index = BM25Index()
    index.add("d1", "the cat sat on the mat")
    index.search("cat mat", k=5)   # [(doc_id, score), ...] best first
"""
from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split on anything that is not a letter or digit."""
    return _TOKEN.findall(text.lower())


class BM25Index:
    """An inverted index ranked with BM25.

    k1 controls term-frequency saturation: higher means repeated terms keep
    adding score for longer. b controls length normalization: 0 ignores
    document length, 1 normalizes fully.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        # term -> {doc_id: number of times the term occurs in that document}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_len: dict[str, int] = {}
        self.total_len = 0

    def __len__(self) -> int:
        return len(self.doc_len)

    @property
    def avg_doc_len(self) -> float:
        return self.total_len / len(self.doc_len) if self.doc_len else 0.0

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self.doc_len:
            raise ValueError(f"document {doc_id!r} is already indexed")
        tokens = tokenize(text)
        self.doc_len[doc_id] = len(tokens)
        self.total_len += len(tokens)
        for term, tf in Counter(tokens).items():
            self.postings[term][doc_id] = tf

    def idf(self, term: str) -> float:
        """Inverse document frequency: rare terms score high, common terms near zero.

        This is the Lucene form. The "1 +" keeps it positive even for a term
        that appears in more than half the documents.
        """
        n = len(self.postings.get(term, ()))
        N = len(self.doc_len)
        return math.log(1 + (N - n + 0.5) / (n + 0.5))

    def term_score(self, term: str, doc_id: str) -> float:
        """The contribution of one query term to one document's score."""
        tf = self.postings.get(term, {}).get(doc_id, 0)
        if tf == 0:
            return 0.0
        norm = 1 - self.b + self.b * self.doc_len[doc_id] / self.avg_doc_len
        return self.idf(term) * tf * (self.k1 + 1) / (tf + self.k1 * norm)

    def score(self, query: str, doc_id: str) -> float:
        return sum(self.term_score(term, doc_id) for term in tokenize(query))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the k best (doc_id, score) pairs, best first.

        Term-at-a-time: walk each query term's posting list and accumulate
        scores, so documents that share no term with the query are never
        touched.
        """
        scores: dict[str, float] = defaultdict(float)
        for term in tokenize(query):
            for doc_id in self.postings.get(term, ()):
                scores[doc_id] += self.term_score(term, doc_id)
        # Sort by score, then doc_id, so ties are deterministic.
        return heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
