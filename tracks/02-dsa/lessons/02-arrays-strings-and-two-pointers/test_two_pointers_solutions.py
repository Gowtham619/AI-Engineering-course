import pytest

from two_pointers_solutions import (is_palindrome, min_window_with_sum, remove_duplicates_sorted,
                                    three_sum)


@pytest.mark.parametrize("text, expected", [
    ("A man, a plan, a canal: Panama", True), ("race a car", False), ("", True), (".,", True),
])
def test_is_palindrome(text, expected):
    assert is_palindrome(text) is expected


def test_remove_duplicates_sorted():
    items = [1, 1, 2, 3, 3, 3, 4]
    count = remove_duplicates_sorted(items)
    assert count == 4 and items[:count] == [1, 2, 3, 4]
    assert remove_duplicates_sorted([]) == 0


def test_three_sum():
    assert three_sum([-1, 0, 1, 2, -1, -4]) == [(-1, -1, 2), (-1, 0, 1)]
    assert three_sum([0, 0, 0, 0]) == [(0, 0, 0)]
    assert three_sum([1, 2, 3]) == []


def test_min_window_with_sum():
    assert min_window_with_sum([2, 3, 1, 2, 4, 3], 7) == 2   # 4 + 3
    assert min_window_with_sum([1, 1, 1], 10) == 0
    assert min_window_with_sum([5], 5) == 1
