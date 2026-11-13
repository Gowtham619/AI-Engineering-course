import bisect

import pytest

from trees_search import (TreeNode, bst_contains, bst_insert, chunks_needed, find, first_true,
                          height, inorder, is_valid_bst, level_order, lower_bound,
                          lowest_common_ancestor, preorder, smallest_chunk_size)


def test_lower_bound_matches_the_standard_library():
    items = [1, 3, 3, 3, 7, 9]
    for target in range(0, 11):
        assert lower_bound(items, target) == bisect.bisect_left(items, target)
    assert lower_bound([], 5) == 0


def test_find():
    items = [1, 3, 3, 7, 9]
    assert find(items, 3) == 1       # the leftmost of the duplicates
    assert find(items, 9) == 4
    assert find(items, 4) == -1 and find(items, 100) == -1 and find([], 1) == -1


def test_first_true():
    assert first_true(0, 100, lambda n: n * n >= 50) == 8
    assert first_true(0, 10, lambda n: True) == 0
    assert first_true(0, 10, lambda n: False) == 11


def test_smallest_chunk_size():
    lengths = [100, 200, 300, 400, 500]
    assert chunks_needed(lengths, 600) == 3            # [100 200 300] [400] [500]
    assert smallest_chunk_size(lengths, 5) == 500      # one paragraph per chunk
    assert smallest_chunk_size(lengths, 1) == 1500     # everything in one chunk
    size = smallest_chunk_size(lengths, 3)
    assert size == 600
    assert chunks_needed(lengths, size) <= 3 < chunks_needed(lengths, size - 1)
    assert smallest_chunk_size([], 3) == 0


@pytest.fixture
def tree():
    #        8
    #      /   \
    #     3     10
    #    / \      \
    #   1   6      14
    #      / \
    #     4   7
    root = None
    for value in (8, 3, 10, 1, 6, 14, 4, 7):
        root = bst_insert(root, value)
    return root


def test_traversals(tree):
    assert inorder(tree) == [1, 3, 4, 6, 7, 8, 10, 14]   # sorted
    assert preorder(tree) == [8, 3, 1, 6, 4, 7, 10, 14]
    assert level_order(tree) == [[8], [3, 10], [1, 6, 14], [4, 7]]
    assert height(tree) == 4
    assert inorder(None) == [] and level_order(None) == [] and height(None) == 0


def test_bst_insert_and_contains(tree):
    assert all(bst_contains(tree, v) for v in (8, 1, 7, 14))
    assert not bst_contains(tree, 5) and not bst_contains(None, 5)
    bst_insert(tree, 6)  # duplicates are ignored
    assert inorder(tree).count(6) == 1


def test_inserting_sorted_values_makes_a_degenerate_tree():
    root = None
    for value in range(1, 51):
        root = bst_insert(root, value)
    assert height(root) == 50  # a linked list in disguise: lookups are O(n)


def test_is_valid_bst(tree):
    assert is_valid_bst(tree) and is_valid_bst(None)
    # 12 is a valid right child of 5 on its own, but the whole left subtree must be below 10.
    sneaky = TreeNode(10, left=TreeNode(5, right=TreeNode(12)), right=TreeNode(15))
    assert not is_valid_bst(sneaky)  # 12 > 10 but lives on 10's left side
    assert not is_valid_bst(TreeNode(5, left=TreeNode(5)))


def test_lowest_common_ancestor(tree):
    assert lowest_common_ancestor(tree, 4, 7).value == 6
    assert lowest_common_ancestor(tree, 1, 7).value == 3
    assert lowest_common_ancestor(tree, 4, 14).value == 8
    assert lowest_common_ancestor(tree, 3, 4).value == 3   # a node can be its own ancestor
