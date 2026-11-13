from tries_index import InvertedIndex, Trie
from tries_index_solutions import (longest_common_prefix, longest_token_match, matches_pattern,
                                   search_without, term_frequencies)


def test_longest_common_prefix():
    assert longest_common_prefix(["interview", "internet", "interval"]) == "inter"
    assert longest_common_prefix(["car", "cart"]) == "car"     # stops where a word ends
    assert longest_common_prefix(["dog", "cat"]) == ""
    assert longest_common_prefix([]) == ""


def test_matches_pattern():
    trie = Trie()
    for word in ["cat", "cot", "cut", "coat", "dog"]:
        trie.insert(word)
    assert matches_pattern(trie, "c.t") == ["cat", "cot", "cut"]
    assert matches_pattern(trie, "...") == ["cat", "cot", "cut", "dog"]
    assert matches_pattern(trie, "co.t") == ["coat"]
    assert matches_pattern(trie, "c.") == []


def make_index():
    index = InvertedIndex()
    for text in ["python web framework", "python snake care", "web design basics",
                 "python python python snake"]:
        index.add(text)
    return index


def test_search_without():
    index = make_index()
    assert search_without(index, "python", "snake") == [0]
    assert search_without(index, "web", "zebra") == [0, 2]


def test_longest_token_match():
    vocabulary = Trie()
    for piece in ["un", "believ", "able", "a", "b"]:
        vocabulary.insert(piece)
    assert longest_token_match("unbelievable", vocabulary) == ["un", "believ", "able"]
    assert longest_token_match("abz", vocabulary) == ["a", "b", "z"]   # z is unknown
    assert longest_token_match("", vocabulary) == []


def test_term_frequencies():
    assert term_frequencies(make_index(), "Python") == {0: 1, 1: 1, 3: 3}
    assert term_frequencies(make_index(), "zebra") == {}
