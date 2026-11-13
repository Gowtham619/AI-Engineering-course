"""Solutions to the coding exercises for lesson 2.5."""
from __future__ import annotations

from collections.abc import Callable, Sequence

from trees_search import TreeNode, first_true


def integer_sqrt(n: int) -> int:
    """Exercise 1: the largest k with k * k <= n, by binary search on the answer."""
    return first_true(0, n, lambda k: (k + 1) * (k + 1) > n)


def search_rotated(items: Sequence[int], target: int) -> int:
    """Exercise 2: find target in a sorted list that was rotated, e.g. [4,5,6,1,2,3].

    At every step, one half is still sorted. Decide which, and whether the
    target lies inside it.
    """
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[lo] <= items[mid]:                 # left half is sorted
            if items[lo] <= target < items[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:                                       # right half is sorted
            if items[mid] < target <= items[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1


def max_batch_size(fits: Callable[[int], bool], upper: int) -> int:
    """Exercise 3: the largest batch size in [1, upper] for which fits(size) is true.

    `fits` is true for small sizes and false for large ones, so search for the
    first size that does not fit and step back one.
    """
    return first_true(1, upper, lambda size: not fits(size)) - 1


def invert(node: TreeNode | None) -> TreeNode | None:
    """Exercise 4: mirror the tree."""
    if node:
        node.left, node.right = invert(node.right), invert(node.left)
    return node


def kth_smallest(root: TreeNode | None, k: int) -> int:
    """Exercise 5: k-th smallest value in a BST, without building the full list.

    An iterative inorder traversal with an explicit stack stops as soon as it
    has visited k nodes.
    """
    stack: list[TreeNode] = []
    node = root
    while stack or node:
        while node:
            stack.append(node)
            node = node.left
        node = stack.pop()
        k -= 1
        if k == 0:
            return node.value
        node = node.right
    raise IndexError("k is larger than the tree")


def path_to(root: TreeNode | None, value: int) -> list[int]:
    """Exercise 6: values from the root down to `value` in a BST, or [] if absent."""
    path = []
    while root:
        path.append(root.value)
        if value == root.value:
            return path
        root = root.left if value < root.value else root.right
    return []
