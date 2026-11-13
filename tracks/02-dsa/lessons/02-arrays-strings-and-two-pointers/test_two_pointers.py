import pytest

from two_pointers import (longest_unique_substring, longest_window_within_budget, max_window_sum,
                          merge_sorted, reverse_in_place, two_sum_sorted)


@pytest.mark.parametrize("items", [[], [1], [1, 2], [1, 2, 3, 4, 5]])
def test_reverse_in_place(items):
    expected = items[::-1]
    reverse_in_place(items)
    assert items == expected


def test_two_sum_sorted():
    numbers = [1, 3, 4, 6, 8, 11]
    assert two_sum_sorted(numbers, 10) == (2, 3)   # 4 + 6
    assert two_sum_sorted(numbers, 12) == (0, 5)   # 1 + 11
    assert two_sum_sorted(numbers, 100) is None
    assert two_sum_sorted([5], 10) is None


def test_merge_sorted():
    assert merge_sorted([1, 4, 9], [2, 3, 10, 11]) == [1, 2, 3, 4, 9, 10, 11]
    assert merge_sorted([], [1, 2]) == [1, 2]
    assert merge_sorted([1, 1], [1]) == [1, 1, 1]


def test_max_window_sum():
    assert max_window_sum([2, 1, 5, 1, 3, 2], 3) == 9   # 5 + 1 + 3
    assert max_window_sum([4], 1) == 4
    assert max_window_sum([-3, -1, -2], 2) == -3
    with pytest.raises(ValueError):
        max_window_sum([1, 2], 3)


@pytest.mark.parametrize("text, expected", [
    ("abcabcbb", 3), ("bbbbb", 1), ("pwwkew", 3), ("", 0), ("abba", 2), ("abcdef", 6),
])
def test_longest_unique_substring(text, expected):
    assert longest_unique_substring(text) == expected


def test_longest_window_within_budget():
    counts = [40, 10, 30, 20, 50, 5]
    assert longest_window_within_budget(counts, 60) == (1, 4)   # 10 + 30 + 20
    assert longest_window_within_budget(counts, 1000) == (0, 6)
    assert longest_window_within_budget(counts, 4) == (0, 0)    # nothing fits
    assert longest_window_within_budget([], 10) == (0, 0)
