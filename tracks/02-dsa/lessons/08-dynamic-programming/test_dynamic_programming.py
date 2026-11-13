import itertools

import pytest

from dynamic_programming import (count_step_sequences, edit_distance, fib_memo, fib_table,
                                 knapsack, longest_common_subsequence, min_coins, viterbi)


def test_fibonacci_both_ways():
    expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
    assert [fib_memo(n) for n in range(11)] == expected
    assert [fib_table(n) for n in range(11)] == expected
    assert fib_table(300) == fib_memo(300)  # instant; the naive recursion would never finish


def test_count_step_sequences():
    assert [count_step_sequences(n) for n in range(6)] == [1, 1, 2, 3, 5, 8]
    assert count_step_sequences(4, steps=(1, 3)) == 3   # 1111, 13, 31


def test_min_coins():
    assert min_coins([1, 3, 4], 6) == 2      # 3 + 3; greedy would use 4 + 1 + 1
    assert min_coins([1, 5, 10, 25], 63) == 6
    assert min_coins([5, 10], 3) is None
    assert min_coins([2], 0) == 0


@pytest.mark.parametrize("a, b, expected", [
    ("kitten", "sitting", 3),
    ("", "abc", 3),
    ("abc", "", 3),
    ("same", "same", 0),
    ("flaw", "lawn", 2),
])
def test_edit_distance(a, b, expected):
    assert edit_distance(a, b) == expected
    assert edit_distance(b, a) == expected  # symmetric


def test_edit_distance_on_words():
    reference = "the cat sat on the mat".split()
    hypothesis = "the cat sit on mat".split()
    assert edit_distance(reference, hypothesis) == 2   # one substitution, one deletion


def test_longest_common_subsequence():
    assert "".join(longest_common_subsequence("ABCBDAB", "BDCABA")) in ("BCBA", "BDAB", "BCAB")
    assert len(longest_common_subsequence("ABCBDAB", "BDCABA")) == 4
    assert longest_common_subsequence("abc", "xyz") == []
    words = longest_common_subsequence("the cat sat on the mat".split(),
                                       "the cat lay on a mat".split())
    assert words == ["the", "cat", "on", "mat"]


def test_knapsack_picks_the_best_combination():
    # (tokens, relevance) for four retrieved chunks, and room for 500 tokens.
    chunks = [(400, 0.9), (250, 0.6), (250, 0.5), (150, 0.1)]
    value, chosen = knapsack(chunks, 500)
    # Greedy takes the most relevant chunk first (400 tokens, 0.9) and then nothing
    # else fits. The two medium chunks together are worth more.
    assert chosen == [1, 2] and value == pytest.approx(1.1)
    brute_force = max(
        sum(chunks[i][1] for i in combo)
        for r in range(len(chunks) + 1) for combo in itertools.combinations(range(4), r)
        if sum(chunks[i][0] for i in combo) <= 500)
    assert value == pytest.approx(brute_force)


def test_knapsack_edge_cases():
    assert knapsack([], 100) == (0.0, [])
    assert knapsack([(50, 1.0)], 10) == (0.0, [])
    assert knapsack([(50, 1.0), (50, 2.0)], 100) == (3.0, [0, 1])


def test_viterbi_finds_the_most_likely_hidden_states():
    states = ("Healthy", "Fever")
    start = {"Healthy": 0.6, "Fever": 0.4}
    transition = {"Healthy": {"Healthy": 0.7, "Fever": 0.3},
                  "Fever": {"Healthy": 0.4, "Fever": 0.6}}
    emission = {"Healthy": {"normal": 0.5, "cold": 0.4, "dizzy": 0.1},
                "Fever": {"normal": 0.1, "cold": 0.3, "dizzy": 0.6}}
    probability, path = viterbi(["normal", "cold", "dizzy"], states, start, transition, emission)
    assert path == ["Healthy", "Healthy", "Fever"]
    assert probability == pytest.approx(0.01512)

    # Check against brute force over all 8 possible paths.
    def path_probability(candidate):
        p = start[candidate[0]] * emission[candidate[0]]["normal"]
        for prev, cur, obs in zip(candidate, candidate[1:], ["cold", "dizzy"]):
            p *= transition[prev][cur] * emission[cur][obs]
        return p

    assert probability == pytest.approx(
        max(path_probability(c) for c in itertools.product(states, repeat=3)))
