# Exercises: 2.5 Trees and binary search

Solutions are in [trees_search_solutions.py](trees_search_solutions.py). Reuse `first_true` and `TreeNode` from the lesson.

## 1. Integer square root

Write `integer_sqrt(n)` returning the largest integer `k` with `k * k <= n`, using `first_true`. No floating point. What is the monotonic question?

## 2. Search a rotated array

A sorted list was rotated: `[4, 5, 6, 7, 0, 1, 2]`. Write `search_rotated(items, target)` in O(log n). Key observation: at every step, at least one half of the current range is still sorted. Work out which, and whether the target lies inside it.

## 3. Largest batch size

`fits(size)` returns `True` if a batch of that size fits in memory, and is expensive to call. It is true for small sizes and false for large ones. Write `max_batch_size(fits, upper)` returning the largest size in `[1, upper]` that fits, or 0 if none does. With `upper = 4096`, how many calls to `fits` are needed at most?

<details>
<summary>Answer</summary>

At most 13: log₂(4096) + 1. Trying sizes one by one could take 4,096 calls, each of which might mean loading a batch onto a GPU.

</details>

## 4. Invert a tree

Write `invert(node)` that mirrors a binary tree by swapping every node's children. What does an inorder traversal of an inverted BST produce?

## 5. k-th smallest in a BST

Write `kth_smallest(root, k)` without building the full sorted list. Use an iterative inorder traversal with an explicit stack, and stop as soon as you have visited `k` nodes.

## 6. Path to a node

Write `path_to(root, value)` returning the values from the root down to `value` in a BST, or an empty list if it is absent. For a document tree, this path is the "breadcrumb": title, section, subsection. Why is it useful to store that with each chunk in a RAG index?

<details>
<summary>Answer</summary>

A chunk on its own often lacks the context that says what it is about; "The limit is 30 days" means little without "Refunds > Digital products". Prepending or storing the section path improves both retrieval and the model's use of the chunk.

</details>

## 7. Stretch: a document outline

Represent a document as a general tree, where each node has a title and a list of children. Write a preorder traversal that prints an indented outline, and a function returning every leaf with its full path. Then write a level-order traversal that returns only the top two levels: a table of contents.
