"""Lesson 2.9: tries for prefix search, inverted indexes for keyword search."""
from __future__ import annotations

import heapq
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# --- Trie -----------------------------------------------------------------------------

class TrieNode:
    __slots__ = ("children", "count")

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.count = 0  # how many times a word ending here was inserted; 0 = not a word


class Trie:
    """A tree in which each edge is one character, so words that share a prefix
    share a path. Finding a prefix costs O(length of the prefix), no matter how
    many words are stored."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self._words = 0

    def insert(self, word: str, count: int = 1) -> None:
        node = self.root
        for char in word:
            node = node.children.setdefault(char, TrieNode())
        if node.count == 0:
            self._words += 1
        node.count += count

    def _find(self, prefix: str) -> TrieNode | None:
        node = self.root
        for char in prefix:
            node = node.children.get(char)  # type: ignore[assignment]
            if node is None:
                return None
        return node

    def __contains__(self, word: str) -> bool:
        node = self._find(word)
        return node is not None and node.count > 0

    def starts_with(self, prefix: str) -> bool:
        return self._find(prefix) is not None

    def _walk(self, node: TrieNode, prefix: str) -> Iterator[tuple[str, int]]:
        if node.count:
            yield prefix, node.count
        for char, child in node.children.items():
            yield from self._walk(child, prefix + char)

    def complete(self, prefix: str, k: int = 5) -> list[str]:
        """The k most frequent words starting with prefix; ties alphabetical."""
        node = self._find(prefix)
        if node is None:
            return []
        best = heapq.nsmallest(k, self._walk(node, prefix), key=lambda pair: (-pair[1], pair[0]))
        return [word for word, _ in best]

    def __len__(self) -> int:
        return self._words


# --- Inverted index ---------------------------------------------------------------------

def intersect(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """IDs present in both sorted lists: the two-pointer merge from lesson 2.2."""
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            result.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return result


class InvertedIndex:
    """Maps each term to the documents containing it, with word positions.

        term -> {doc_id: [positions]}

    Document IDs are assigned in increasing order, so every posting list is
    sorted by construction.
    """

    def __init__(self) -> None:
        self._postings: defaultdict[str, dict[int, list[int]]] = defaultdict(dict)
        self.documents: list[str] = []

    def add(self, text: str) -> int:
        doc_id = len(self.documents)
        self.documents.append(text)
        for position, term in enumerate(tokenize(text)):
            self._postings[term].setdefault(doc_id, []).append(position)
        return doc_id

    def postings(self, term: str) -> list[int]:
        """Sorted IDs of the documents containing term."""
        return list(self._postings.get(term, ()))

    def search_all(self, query: str) -> list[int]:
        """Documents containing every query term (AND).

        Intersect the shortest lists first: the running result can only
        shrink, so starting small keeps every later step cheap.
        """
        lists = sorted((self.postings(term) for term in tokenize(query)), key=len)
        if not lists:
            return []
        result = lists[0]
        for postings in lists[1:]:
            result = intersect(result, postings)
            if not result:
                break
        return result

    def search_any(self, query: str) -> list[int]:
        """Documents containing at least one query term (OR)."""
        found: set[int] = set()
        for term in tokenize(query):
            found.update(self._postings.get(term, ()))
        return sorted(found)

    def search_phrase(self, phrase: str) -> list[int]:
        """Documents containing the terms next to each other, in order.

        For each candidate document, look for a position p of the first term
        such that term i occurs at p + i for every later term.
        """
        terms = tokenize(phrase)
        if not terms:
            return []
        matches = []
        for doc_id in self.search_all(phrase):
            later = [set(self._postings[term][doc_id]) for term in terms[1:]]
            if any(all(start + offset in positions
                       for offset, positions in enumerate(later, start=1))
                   for start in self._postings[terms[0]][doc_id]):
                matches.append(doc_id)
        return matches

    @property
    def vocabulary(self) -> list[str]:
        return sorted(self._postings)
