import math

import pytest

from trees_search import bst_insert, inorder
from trees_search_solutions import (integer_sqrt, invert, kth_smallest, max_batch_size, path_to,
                                    search_rotated)


def test_integer_sqrt():
    for n in (0, 1, 2, 15, 16, 17, 10**12):
        assert integer_sqrt(n) == math.isqrt(n)


def test_search_rotated():
    items = [4, 5, 6, 7, 0, 1, 2]
    assert [search_rotated(items, t) for t in items] == list(range(7))
    assert search_rotated(items, 3) == -1 and search_rotated([], 1) == -1
    assert search_rotated([1, 2, 3], 2) == 1  # not rotated at all


def test_max_batch_size():
    calls = []

    def fits(size):
        calls.append(size)
        return size * 3 <= 1000  # pretend each item needs 3 units of memory out of 1000

    assert max_batch_size(fits, upper=4096) == 333
    assert len(calls) <= 13                      # log2(4096) + 1, not 4096 attempts
    assert max_batch_size(lambda size: True, upper=64) == 64
    assert max_batch_size(lambda size: False, upper=64) == 0


@pytest.fixture
def tree():
    root = None
    for value in (8, 3, 10, 1, 6, 14, 4, 7):
        root = bst_insert(root, value)
    return root


def test_invert(tree):
    assert inorder(invert(tree)) == [14, 10, 8, 7, 6, 4, 3, 1]
    assert invert(None) is None


def test_kth_smallest(tree):
    assert [kth_smallest(tree, k) for k in (1, 4, 8)] == [1, 6, 14]
    with pytest.raises(IndexError):
        kth_smallest(tree, 9)


def test_path_to(tree):
    assert path_to(tree, 7) == [8, 3, 6, 7]
    assert path_to(tree, 8) == [8]
    assert path_to(tree, 5) == []
