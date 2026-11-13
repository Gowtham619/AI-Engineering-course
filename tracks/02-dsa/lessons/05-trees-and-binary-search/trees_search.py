"""Lesson 2.5: binary search in its three forms, and binary trees."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass


# --- Binary search ------------------------------------------------------------------

def lower_bound(items: Sequence[float], target: float) -> int:
    """Index of the first item >= target; len(items) if there is none.

    This "leftmost position" form is the one to memorize: it handles
    duplicates, missing targets and insertion points with one loop.
    The range [lo, hi) always contains the answer.
    """
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] < target:
            lo = mid + 1      # everything up to mid is too small
        else:
            hi = mid          # mid might be the answer
    return lo


def find(items: Sequence[float], target: float) -> int:
    """Index of target in a sorted sequence, or -1."""
    i = lower_bound(items, target)
    return i if i < len(items) and items[i] == target else -1


def first_true(lo: int, hi: int, predicate: Callable[[int], bool]) -> int:
    """Smallest n in [lo, hi] for which predicate(n) is true, or hi + 1 if none.

    Requires the predicate to be monotonic: false, false, ..., true, true.
    This is binary search with no array at all.
    """
    hi += 1
    while lo < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def chunks_needed(lengths: Sequence[int], chunk_size: int) -> int:
    """How many chunks if consecutive paragraphs are packed greedily."""
    chunks, used = 1, 0
    for length in lengths:
        if used + length > chunk_size:
            chunks += 1
            used = 0
        used += length
    return chunks


def smallest_chunk_size(lengths: Sequence[int], max_chunks: int) -> int:
    """Smallest chunk size that fits consecutive paragraphs into max_chunks chunks.

    "Binary search on the answer": a bigger chunk size never needs more chunks,
    so "does size s work?" flips from false to true exactly once.
    """
    if not lengths:
        return 0
    return first_true(max(lengths), sum(lengths),
                      lambda size: chunks_needed(lengths, size) <= max_chunks)


# --- Binary trees ---------------------------------------------------------------------

@dataclass
class TreeNode:
    value: int
    left: TreeNode | None = None
    right: TreeNode | None = None


def inorder(node: TreeNode | None) -> list[int]:
    """Left, node, right. On a binary search tree this yields sorted order."""
    if node is None:
        return []
    return inorder(node.left) + [node.value] + inorder(node.right)


def preorder(node: TreeNode | None) -> list[int]:
    """Node, left, right: a parent before its children, like a table of contents."""
    if node is None:
        return []
    return [node.value] + preorder(node.left) + preorder(node.right)


def level_order(root: TreeNode | None) -> list[list[int]]:
    """Breadth first, one list per depth, using a queue."""
    levels: list[list[int]] = []
    queue = deque([root] if root else [])
    while queue:
        level = []
        for _ in range(len(queue)):  # exactly the nodes of the current depth
            node = queue.popleft()
            level.append(node.value)
            queue.extend(child for child in (node.left, node.right) if child)
        levels.append(level)
    return levels


def height(node: TreeNode | None) -> int:
    """Number of nodes on the longest path from here down to a leaf."""
    if node is None:
        return 0
    return 1 + max(height(node.left), height(node.right))


# --- Binary search trees: left subtree < node < right subtree ---------------------------

def bst_insert(root: TreeNode | None, value: int) -> TreeNode:
    if root is None:
        return TreeNode(value)
    if value < root.value:
        root.left = bst_insert(root.left, value)
    elif value > root.value:
        root.right = bst_insert(root.right, value)
    return root


def bst_contains(root: TreeNode | None, value: int) -> bool:
    """Each comparison discards a whole subtree: O(height)."""
    while root:
        if value == root.value:
            return True
        root = root.left if value < root.value else root.right
    return False


def is_valid_bst(node: TreeNode | None, low: float = float("-inf"),
                 high: float = float("inf")) -> bool:
    """Every node must lie strictly between the bounds set by its ancestors.

    Checking only parent against child is the classic wrong answer.
    """
    if node is None:
        return True
    if not low < node.value < high:
        return False
    return (is_valid_bst(node.left, low, node.value)
            and is_valid_bst(node.right, node.value, high))


def lowest_common_ancestor(root: TreeNode | None, a: int, b: int) -> TreeNode | None:
    """In a BST, the first node whose value lies between a and b."""
    while root:
        if a < root.value and b < root.value:
            root = root.left
        elif a > root.value and b > root.value:
            root = root.right
        else:
            return root
    return None
