# 2.5 Trees and binary search

**Time:** about 3.5 hours. **Prerequisites:** 2.1, 2.4.

**After this lesson you can:**

- Write a binary search that is correct on duplicates, missing values and empty input
- Apply binary search to a range of possible answers, with no array involved
- Traverse a binary tree in depth-first and breadth-first order
- Explain binary search trees and why balance matters

## Why it matters

Binary search is the first algorithm everyone learns and one that most people get wrong under pressure. Its general form, searching over possible answers, is a quietly powerful tool: finding the largest batch size that fits in GPU memory, the smallest chunk size that keeps a document under a limit, or a similarity threshold that hits a target precision are all binary searches.

Trees are how hierarchy is represented. A document is a tree of sections, HTML and JSON are trees, an agent's subtasks form a tree, and tree-shaped indexes are how databases find rows. Traversal order is the difference between reading a document top to bottom and reading it level by level.

## Concept

### Binary search, the version to memorize

There are many ways to write binary search and most have a subtle bug. Learn one form that always works: find the **first position whose value is at least the target**.

```python
def lower_bound(items, target):
    lo, hi = 0, len(items)          # the answer is somewhere in [lo, hi]
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] < target:
            lo = mid + 1            # mid and everything before it are too small
        else:
            hi = mid                # mid might be the answer; keep it
    return lo
```

Trace it for target 7 in `[1, 3, 3, 3, 7, 9]`:

| lo | hi | mid | items[mid] | Decision |
|---|---|---|---|---|
| 0 | 6 | 3 | 3 | Too small: lo = 4 |
| 4 | 6 | 5 | 9 | Not too small: hi = 5 |
| 4 | 5 | 4 | 7 | Not too small: hi = 4 |
| 4 | 4 | | | Done: 4 |

This one loop answers several questions. Is the target present? Check `items[lo] == target`. Where would it be inserted? At `lo`. With duplicates, which one? The leftmost. It never reads out of bounds and never loops forever, because the range shrinks on every step.

### Binary search on the answer

Binary search needs no array. It needs a yes/no question whose answer flips exactly once as a number grows: no, no, no, yes, yes, yes. Then it finds the flip point in O(log n) questions.

Example: paragraphs of lengths `[100, 200, 300, 400, 500]` must be packed, in order, into at most 3 chunks. What is the smallest chunk size that works?

- A bigger chunk size never needs more chunks, so "does size `s` fit in 3 chunks?" is monotonic.
- The answer lies between 500 (the largest paragraph) and 1,500 (everything in one chunk).
- Binary search that range, asking the question each time. Size 599 needs 4 chunks; size 600 needs 3. The answer is 600.

Checking one candidate is easy even though computing the optimum directly is not. Whenever a problem says "minimize the maximum" or "find the largest value such that", try this.

### Binary trees

A binary tree is a set of nodes where each has up to two children, left and right. Two families of traversal:

**Depth-first** goes down before across, and is naturally recursive. The three orders differ only in when the node itself is visited:

| Order | Visits | Typical use |
|---|---|---|
| Preorder | Node, left, right | A parent before its children: printing an outline, copying a tree |
| Inorder | Left, node, right | Sorted order, on a binary search tree |
| Postorder | Left, right, node | Children before the parent: computing sizes, deleting |

**Breadth-first** (level order) visits all nodes at depth 1, then depth 2, and so on, using a queue.

Most tree problems are solved by a recursive function that answers the question for a node using the answers from its children: `height(node) = 1 + max(height(left), height(right))`.

### Binary search trees

A binary search tree (BST) keeps an ordering rule: everything in a node's left subtree is smaller than the node, everything in its right subtree is larger. Searching compares with the current node and discards a whole subtree each step, which is binary search over a linked structure.

The cost is O(height). In a balanced tree the height is about log₂ n. But insert already-sorted values into a plain BST and every node becomes a right child: the tree degenerates into a linked list with height `n`. Self-balancing trees (red-black, AVL) and B-trees fix this by rearranging on insert, and they are what databases and ordered-map libraries actually use.

## Build it from scratch

[trees_search.py](trees_search.py), tested in [test_trees_search.py](test_trees_search.py).

`first_true` is the general answer-search, reusable for any monotonic predicate:

```python
def first_true(lo, hi, predicate):
    hi += 1
    while lo < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo

def smallest_chunk_size(lengths, max_chunks):
    return first_true(max(lengths), sum(lengths),
                      lambda size: chunks_needed(lengths, size) <= max_chunks)
```

It is `lower_bound` with a function in place of an array lookup.

The test tree used throughout:

```
        8
      /   \
     3     10
    / \      \
   1   6      14
      / \
     4   7
```

Inorder gives `1 3 4 6 7 8 10 14`, sorted. Level order gives `[8] [3 10] [1 6 14] [4 7]`.

Study `is_valid_bst`. The tempting implementation compares each node only with its children, and it is wrong: a node deep in the left subtree can be larger than the root while still being a correct child of its own parent. The right version passes down the allowed range:

```python
def is_valid_bst(node, low=-inf, high=inf):
    if node is None:
        return True
    if not low < node.value < high:
        return False
    return (is_valid_bst(node.left, low, node.value)
            and is_valid_bst(node.right, node.value, high))
```

One test inserts 1 to 50 in order and asserts the height is 50: the degenerate case, made visible.

## In production

- `bisect.bisect_left` is `lower_bound`; use it. `bisect.insort` keeps a list sorted on insert.
- Python has no built-in balanced tree. The `sortedcontainers` library provides sorted lists and dicts. Databases use B-trees for indexes (lesson 13.2).
- Hierarchical document structure (title, sections, subsections, paragraphs) is a tree, and structure-aware chunking (lesson 8.3) walks it so that chunks respect section boundaries.
- Finding the largest batch size that does not run out of memory, a learning rate range, or a score threshold for a target precision are all answer-searches. Each probe may be expensive, so O(log n) probes matter.
- KD-trees and ball trees search low-dimensional vectors, but fail in the hundreds of dimensions embeddings have; lesson 2.10 covers what replaces them.

## Pitfalls

- **Inconsistent bounds.** Mixing inclusive and exclusive ends causes off-by-one errors and infinite loops. Pick the half-open form above and always use it.
- **`hi = mid - 1` when `mid` could be the answer.** You skip it.
- **Binary search on unsorted data, or a predicate that is not monotonic.** No error; just a wrong answer.
- **Validating a BST by comparing only parent and child.**
- **Deep recursion.** A degenerate tree of 10,000 nodes exceeds Python's recursion limit; use an explicit stack.
- **Forgetting the empty tree.** Every tree function must handle `None`.

## Exercises

See [exercises.md](exercises.md). Solutions: [trees_search_solutions.py](trees_search_solutions.py).

## Quiz

1. What does `lower_bound` return when the target is larger than every item?
2. What property must a yes/no question have for binary search on the answer to work?
3. Which traversal of a BST yields sorted order?
4. Which traversal uses a queue?
5. Why can a BST lookup be O(n)?
6. Why is comparing each node with its children not enough to validate a BST?

<details>
<summary>Answers</summary>

1. `len(items)`: the position just past the end.
2. Monotonic: once the answer becomes yes it stays yes.
3. Inorder.
4. Level order (breadth-first).
5. If values were inserted in sorted order, the tree is a chain of height n.
6. The rule applies to whole subtrees: a descendant can violate a bound set by an ancestor while satisfying its own parent.

</details>

## Interview questions

1. **Implement binary search. What if there are duplicates?** The leftmost-position form; explain the loop invariant and why it terminates.
2. **Find the smallest capacity, speed or size such that a job finishes within a limit.** Recognise answer-search: bounds, a monotonic feasibility check, O(log(range) × cost of a check).
3. **Validate a binary search tree.** Pass down bounds, or check that the inorder traversal is strictly increasing.
4. **Level-order traversal of a tree.** A queue, processing one level per outer iteration.
5. **Lowest common ancestor in a BST.** Walk from the root to the first node whose value lies between the two; O(height).
6. **You need the largest batch size that fits on a GPU. How do you find it quickly?** Double until it fails, then binary search between the last success and the first failure.
