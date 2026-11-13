"""P03 reference solution: keyword search with ranking, plus autocomplete.

    uv run python projects/P03-search-engine/solution/p03_search.py

Three structures from Track 2 working together:

    inverted index   term -> sorted document IDs and term frequencies   (2.9)
    binary search    to intersect a short posting list with long ones   (2.5)
    heap             to keep the best k results                         (2.6)
    trie             term prefixes -> most frequent completions         (2.9)
"""
from __future__ import annotations

import heapq
import math
import re
import statistics
import time
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable

from aicourse.corpus import generate_corpus

_TOKEN = re.compile(r"[a-z0-9]+")
MAX_SUGGESTIONS = 10


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def most_common_terms(documents: Iterable[str], n: int) -> frozenset[str]:
    """The n most frequent terms: a simple way to derive stop words from a corpus."""
    counts: Counter[str] = Counter()
    for document in documents:
        counts.update(tokenize(document))
    return frozenset(term for term, _ in counts.most_common(n))


class _TrieNode:
    __slots__ = ("children", "count", "top")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.count = 0
        self.top: list[tuple[int, str]] = []  # best completions below here: (-count, word)


class SearchEngine:
    def __init__(self, stop_words: frozenset[str] = frozenset(), k1: float = 1.2,
                 b: float = 0.75) -> None:
        self.stop_words = stop_words
        self.k1, self.b = k1, b
        self.documents: list[str] = []
        # Two parallel lists per term. Document IDs only grow, so both stay sorted by ID.
        self._doc_ids: dict[str, list[int]] = {}
        self._tfs: dict[str, list[int]] = {}
        self._doc_len: list[int] = []
        self._total_len = 0
        self._trie = _TrieNode()
        self._trie_built = False

    # --- indexing -----------------------------------------------------------------------

    def add(self, text: str) -> int:
        doc_id = len(self.documents)
        self.documents.append(text)
        terms = [t for t in tokenize(text) if t not in self.stop_words]
        self._doc_len.append(len(terms))
        self._total_len += len(terms)
        for term, tf in Counter(terms).items():
            self._doc_ids.setdefault(term, []).append(doc_id)
            self._tfs.setdefault(term, []).append(tf)
        self._trie_built = False
        return doc_id

    def add_all(self, documents: Iterable[str]) -> None:
        for document in documents:
            self.add(document)

    def _build_trie(self) -> None:
        """Insert every term, then give each node its best completions.

        Storing the answer at each node costs memory and build time, and makes
        a suggestion a walk down the prefix with nothing to search afterwards.
        """
        self._trie = _TrieNode()
        for term, doc_ids in self._doc_ids.items():
            node = self._trie
            for char in term:
                node = node.children.setdefault(char, _TrieNode())
            node.count = len(doc_ids)  # rank suggestions by how many documents contain the term

        def fill(node: _TrieNode, prefix: str) -> list[tuple[int, str]]:
            candidates = [(-node.count, prefix)] if node.count else []
            for char, child in node.children.items():
                candidates.extend(fill(child, prefix + char))
            node.top = heapq.nsmallest(MAX_SUGGESTIONS, candidates)
            return node.top

        fill(self._trie, "")
        self._trie_built = True

    # --- searching ----------------------------------------------------------------------

    def _idf(self, term: str) -> float:
        n, total = len(self._doc_ids[term]), len(self.documents)
        return math.log(1 + (total - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """The k best documents containing every query term: (doc_id, BM25 score)."""
        terms = list(dict.fromkeys(t for t in tokenize(query) if t not in self.stop_words))
        if not terms or any(term not in self._doc_ids for term in terms):
            return []
        terms.sort(key=lambda term: len(self._doc_ids[term]))  # rarest first
        rarest, others = terms[0], terms[1:]
        idf = {term: self._idf(term) for term in terms}
        average_len = self._total_len / len(self.documents)
        k1, b = self.k1, self.b

        def term_score(term: str, tf: int, norm: float) -> float:
            return idf[term] * tf * (k1 + 1) / (tf + k1 * norm)

        scored: list[tuple[float, int]] = []
        for doc_id, tf in zip(self._doc_ids[rarest], self._tfs[rarest]):
            norm = 1 - b + b * self._doc_len[doc_id] / average_len
            score = term_score(rarest, tf, norm)
            for term in others:
                ids = self._doc_ids[term]
                i = bisect_left(ids, doc_id)          # binary search in the longer list
                if i == len(ids) or ids[i] != doc_id:
                    break                             # this document lacks a term
                score += term_score(term, self._tfs[term][i], norm)
            else:
                scored.append((score, -doc_id))       # -doc_id: ties go to the lower ID
        return [(-negative_id, score) for score, negative_id in heapq.nlargest(k, scored)]

    def suggest(self, prefix: str, k: int = 5) -> list[str]:
        """Complete the last word being typed, keeping the words before it."""
        if not self._trie_built:
            self._build_trie()
        *head, last = prefix.lower().split(" ")
        node = self._trie
        for char in last:
            node = node.children.get(char)  # type: ignore[assignment]
            if node is None:
                return []
        if not last:
            return []
        return [" ".join([*head, word]) for _, word in node.top[:k]]


def benchmark(n_docs: int = 100_000, n_queries: int = 300) -> dict[str, float]:
    """Build an index over a synthetic corpus and time searches and suggestions."""
    documents = generate_corpus(n_docs)
    start = time.perf_counter()
    engine = SearchEngine(stop_words=most_common_terms(documents, 25))
    engine.add_all(documents)
    engine.suggest("a")  # builds the trie
    build_seconds = time.perf_counter() - start

    # Queries are one, two or three words taken from real documents, so they have
    # matches. One-word queries are the expensive ones: every match must be scored.
    queries = []
    for document in documents[:: max(1, n_docs // n_queries)][:n_queries]:
        words = [w for w in tokenize(document) if w not in engine.stop_words]
        queries.append(" ".join(words[:1 + len(queries) % 3]))

    def time_ms(fn, argument) -> float:
        start = time.perf_counter()
        fn(argument)
        return (time.perf_counter() - start) * 1000

    search_ms = sorted(time_ms(engine.search, q) for q in queries)
    suggest_ms = sorted(time_ms(engine.suggest, q[:3]) for q in queries)
    return {
        "documents": n_docs,
        "terms": len(engine._doc_ids),
        "build_seconds": build_seconds,
        "search_median_ms": statistics.median(search_ms),
        "search_p95_ms": search_ms[int(0.95 * len(search_ms))],
        "search_max_ms": search_ms[-1],
        "suggest_median_ms": statistics.median(suggest_ms),
        "suggest_max_ms": suggest_ms[-1],
    }


if __name__ == "__main__":
    for name, value in benchmark().items():
        print(f"{name:20} {value:,.3f}" if isinstance(value, float) else f"{name:20} {value:,}")
