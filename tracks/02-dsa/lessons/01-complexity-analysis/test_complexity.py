import math

import pytest

from complexity import (DynamicArray, binary_search, doubling_ratios, has_duplicate_linear,
                        has_duplicate_quadratic, linear_search)


def test_linear_search_counts_comparisons():
    items = list(range(100))
    assert linear_search(items, 0) == (0, 1)       # best case
    assert linear_search(items, 99) == (99, 100)   # worst case
    assert linear_search(items, -5) == (-1, 100)   # not found: looked at everything


@pytest.mark.parametrize("n", [1, 2, 10, 1_000, 1_000_000])
def test_binary_search_needs_at_most_log2_n_plus_one_comparisons(n):
    items = range(n)
    limit = math.floor(math.log2(n)) + 1
    for target in (0, n // 2, n - 1, n):  # n is not in the range
        index, comparisons = binary_search(items, target)
        assert index == (target if target < n else -1)
        assert comparisons <= limit


def test_binary_search_on_empty_sequence():
    assert binary_search([], 3) == (-1, 0)


@pytest.mark.parametrize("fn", [has_duplicate_quadratic, has_duplicate_linear])
def test_duplicate_checks_agree(fn):
    assert fn([1, 2, 3, 2]) is True
    assert fn([1, 2, 3]) is False
    assert fn([]) is False


def test_dynamic_array_behaves_like_a_list():
    array = DynamicArray()
    for i in range(10):
        array.append(i * i)
    assert len(array) == 10 and array[3] == 9
    with pytest.raises(IndexError):
        array[10]


@pytest.mark.parametrize("n", [10, 1_000, 50_000])
def test_appending_n_items_copies_fewer_than_2n_elements(n):
    array = DynamicArray()
    for i in range(n):
        array.append(i)
    assert array.copies < 2 * n  # so each append costs O(1) on average


def test_doubling_ratio_separates_linear_from_quadratic():
    # Count operations rather than time, so the test is exact and fast.
    def quadratic_ops(n):
        return sum(1 for i in range(n) for j in range(i + 1, n))

    sizes = [100, 200, 400]
    counts = [quadratic_ops(n) for n in sizes]
    assert [round(b / a) for a, b in zip(counts, counts[1:])] == [4, 4]

    ratios = doubling_ratios(has_duplicate_quadratic, lambda n: list(range(n)), [200, 400, 800])
    assert all(ratio > 2.5 for ratio in ratios)  # loose: timing is noisy
