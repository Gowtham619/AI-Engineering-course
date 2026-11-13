"""Solutions to the coding exercises for lesson 2.9."""
from __future__ import annotations

from collections.abc import Sequence

from tries_index import InvertedIndex, Trie, TrieNode, tokenize


def longest_common_prefix(words: Sequence[str]) -> str:
    """Exercise 1: insert the words, then walk down while there is one child
    and no word has ended."""
    if not words:
        return ""
    trie = Trie()
    for word in words:
        trie.insert(word)
    prefix, node = "", trie.root
    while len(node.children) == 1 and node.count == 0:
        char, node = next(iter(node.children.items()))
        prefix += char
    return prefix


def matches_pattern(trie: Trie, pattern: str) -> list[str]:
    """Exercise 2: words matching a pattern in which '.' stands for any one character."""
    found: list[str] = []

    def search(node: TrieNode, i: int, built: str) -> None:
        if i == len(pattern):
            if node.count:
                found.append(built)
            return
        char = pattern[i]
        if char == ".":
            for letter, child in node.children.items():
                search(child, i + 1, built + letter)
        elif char in node.children:
            search(node.children[char], i + 1, built + char)

    search(trie.root, 0, "")
    return sorted(found)


def search_without(index: InvertedIndex, include: str, exclude: str) -> list[int]:
    """Exercise 3: documents with every `include` term and no `exclude` term."""
    excluded = set(index.search_any(exclude))
    return [doc_id for doc_id in index.search_all(include) if doc_id not in excluded]


def longest_token_match(text: str, vocabulary: Trie) -> list[str]:
    """Exercise 4: greedy longest-match tokenization, as WordPiece-style
    tokenizers do. At each position take the longest vocabulary entry; if none
    matches, emit the single character as an unknown piece."""
    pieces = []
    i = 0
    while i < len(text):
        node, longest = vocabulary.root, 0
        for j in range(i, len(text)):
            node = node.children.get(text[j])  # type: ignore[assignment]
            if node is None:
                break
            if node.count:
                longest = j - i + 1
        length = longest or 1
        pieces.append(text[i:i + length])
        i += length
    return pieces


def term_frequencies(index: InvertedIndex, term: str) -> dict[int, int]:
    """Exercise 5: how many times a term occurs in each document that has it.

    This, plus the number of documents containing the term, is everything
    BM25 needs (lesson 7.2).
    """
    (term,) = tokenize(term)
    return {doc_id: len(positions) for doc_id, positions in index._postings.get(term, {}).items()}
