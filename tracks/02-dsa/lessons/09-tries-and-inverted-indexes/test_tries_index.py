import pytest

from tries_index import InvertedIndex, Trie, intersect, tokenize


@pytest.fixture
def trie():
    t = Trie()
    for word, count in [("search", 50), ("seat", 5), ("sea", 20), ("season", 20), ("send", 8),
                        ("apple", 3)]:
        t.insert(word, count)
    return t


def test_trie_membership_and_prefixes(trie):
    assert "sea" in trie and "search" in trie
    assert "se" not in trie            # a prefix of words, but not itself a word
    assert trie.starts_with("se") and not trie.starts_with("x")
    assert "seasons" not in trie
    assert len(trie) == 6


def test_trie_complete_ranks_by_frequency(trie):
    assert trie.complete("sea", k=3) == ["search", "sea", "season"]   # sea/season tie: alphabetical
    assert trie.complete("se", k=10) == ["search", "sea", "season", "send", "seat"]
    assert trie.complete("zzz") == [] and trie.complete("apple") == ["apple"]


def test_trie_insert_accumulates_counts(trie):
    trie.insert("seat", 100)
    assert trie.complete("s", k=1) == ["seat"]
    assert len(trie) == 6


def test_shared_prefixes_share_nodes():
    t = Trie()
    t.insert("car")
    t.insert("cart")
    t.insert("care")

    def count_nodes(node):
        return 1 + sum(count_nodes(child) for child in node.children.values())

    assert count_nodes(t.root) == 6   # root, c, a, r, t, e: not 1 + 3 + 4 + 4


def test_intersect():
    assert intersect([1, 3, 5, 7, 9], [2, 3, 4, 7, 10]) == [3, 7]
    assert intersect([], [1]) == [] and intersect([1, 2], [3]) == []


@pytest.fixture
def index():
    idx = InvertedIndex()
    for text in ["The quick brown fox jumps.",              # 0
                 "A quick guide to vector search.",          # 1
                 "Brown bears and the quick brown fox.",     # 2
                 "Vector databases store embeddings.",       # 3
                 "Search engines use an inverted index."]:   # 4
        idx.add(text)
    return idx


def test_tokenize():
    assert tokenize("Hello, World! It's 2026.") == ["hello", "world", "it", "s", "2026"]


def test_postings_are_sorted_document_ids(index):
    assert index.postings("quick") == [0, 1, 2]
    assert index.postings("vector") == [1, 3]
    assert index.postings("missing") == []


def test_search_all_requires_every_term(index):
    assert index.search_all("quick brown") == [0, 2]
    assert index.search_all("quick search") == [1]
    assert index.search_all("quick embeddings") == []
    assert index.search_all("quick zebra") == [] and index.search_all("") == []


def test_search_any_needs_only_one_term(index):
    assert index.search_any("vector fox") == [0, 1, 2, 3]
    assert index.search_any("zebra") == []


def test_search_phrase_needs_adjacent_terms_in_order(index):
    assert index.search_phrase("quick brown fox") == [0, 2]
    assert index.search_phrase("brown quick") == []           # both words present, wrong order
    assert index.search_phrase("vector search") == [1]
    assert index.search_phrase("brown bears") == [2]
    assert index.search_phrase("quick") == [0, 1, 2]


def test_vocabulary(index):
    assert index.vocabulary[:3] == ["a", "an", "and"]
