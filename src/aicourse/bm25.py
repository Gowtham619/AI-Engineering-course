"""BM25 keyword search, reusable. Lesson 7.2 builds it from scratch; lesson 7.3 adds analyzers and fields.

    from aicourse.bm25 import BM25, simple_analyzer
    index = BM25(analyzer=simple_analyzer)
    index.add_all(docs)                 # {doc_id: text}
    index.search("battery life", k=10)  # [(doc_id, score), ...] best first

An analyzer turns text into terms. The same analyzer must be used for
documents and queries, or they will not match.
"""
from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable

Analyzer = Callable[[str], list[str]]
_TOKEN = re.compile(r"[a-z0-9]+")


def simple_analyzer(text: str) -> list[str]:
    """Lowercase and split on anything that is not a letter or digit (lesson 7.2's tokenizer)."""
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75, analyzer: Analyzer = simple_analyzer,
                 field_weights: dict[str, float] | None = None) -> None:
        """`field_weights` scores separate fields, e.g. {"title": 2.0, "body": 1.0}: documents are then
        dicts of field -> text, and a term in the title counts twice (BM25F-style weighting)."""
        self.k1, self.b, self.analyzer = k1, b, analyzer
        self.field_weights = field_weights
        self.postings: dict[str, dict[str, float]] = defaultdict(dict)
        self.doc_len: dict[str, float] = {}
        self.total_len = 0.0

    def __len__(self) -> int:
        return len(self.doc_len)

    def _weighted_terms(self, doc) -> Counter:
        if self.field_weights is None:
            return Counter(self.analyzer(doc))
        counts: Counter = Counter()
        for name, weight in self.field_weights.items():
            for term in self.analyzer(doc.get(name, "")):
                counts[term] += weight
        return counts

    def add(self, doc_id: str, doc) -> None:
        if doc_id in self.doc_len:
            raise ValueError(f"document {doc_id!r} is already indexed")
        counts = self._weighted_terms(doc)
        length = sum(counts.values())
        self.doc_len[doc_id] = length
        self.total_len += length
        for term, tf in counts.items():
            self.postings[term][doc_id] = tf

    def add_all(self, docs: dict) -> BM25:
        for doc_id, doc in docs.items():
            self.add(doc_id, doc)
        return self

    def idf(self, term: str) -> float:
        n, N = len(self.postings.get(term, ())), len(self.doc_len)
        return math.log(1 + (N - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Term-at-a-time scoring over posting lists, then the k best."""
        average = self.total_len / len(self.doc_len) if self.doc_len else 1.0
        scores: dict[str, float] = defaultdict(float)
        for term, query_tf in Counter(self.analyzer(query)).items():
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings.items():
                norm = 1 - self.b + self.b * self.doc_len[doc_id] / average
                scores[doc_id] += query_tf * idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return heapq.nsmallest(k, scores.items(), key=lambda pair: (-pair[1], pair[0]))   # ties: lower id first

    def run(self, queries: list[tuple[str, str]], k: int = 100) -> dict[str, list[str]]:
        """A run for aicourse.ireval: query id -> ranked document ids."""
        return {qid: [d for d, _ in self.search(text, k)] for qid, text in queries}
