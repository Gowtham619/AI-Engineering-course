# 2.6 Heaps and top-k

**Time:** about 2.5 hours. **Prerequisites:** 2.1, 2.5.

**After this lesson you can:**

- Explain how a binary heap is stored in an array and why push and pop are O(log n)
- Find the top k of n items in O(n log k) time and O(k) memory
- Merge several sorted lists with a heap
- Build a priority queue with stable tie-breaking

## Why it matters

"Give me the best k" is the final step of every retrieval system. BM25 scores thousands of documents and returns ten. Vector search scores candidates and returns five. A reranker scores fifty and keeps three. Sorting everything to take the first few is wasteful, and when scores arrive as a stream it is impossible. The heap is the structure built for exactly this, and you have already used it: `heapq.nsmallest` in lesson 7.2's `search`.

Heaps also drive anything that says "do the most important thing next": Dijkstra's algorithm (lesson 2.7), beam search in text generation, and job schedulers.

## Concept

### What a heap is

A binary min-heap is a binary tree with one rule: **a parent is never larger than its children**. It follows that the smallest item is at the root. Nothing else is ordered; siblings can be in any order. That weak guarantee is what makes a heap cheap to maintain.

The tree is not built from nodes. It is stored level by level in a plain list, and positions are computed:

```
list:   [1, 3, 2, 7, 4, 5]          tree:        1
index:   0  1  2  3  4  5                      /   \
                                               3     2
children of i:  2i + 1 and 2i + 2            / \   /
parent of i:    (i - 1) // 2                7   4 5
```

**Push**: append at the end, then swap upward while the item is smaller than its parent. **Pop**: take the root, move the last item to the root, then swap downward with the smaller child until the rule holds. Both follow one path between root and leaf, and the tree's height is log₂ n, so both are O(log n). Reading the minimum is O(1).

| | Sorted list | Heap |
|---|---|---|
| Insert | O(n) | O(log n) |
| Get the minimum | O(1) | O(1) |
| Remove the minimum | O(1) or O(n) | O(log n) |
| Build from n items | O(n log n) | O(n) |

### Top-k with a small heap

To find the 3 highest scores among `0.2, 0.9, 0.5, 0.7, 0.1`, keep a **min**-heap holding the best 3 seen so far. Its root is the weakest of the current best, the one a newcomer has to beat.

| Score | Heap after (root first) | Note |
|---|---|---|
| 0.2 | 0.2 | Fewer than 3: push |
| 0.9 | 0.2, 0.9 | Push |
| 0.5 | 0.2, 0.9, 0.5 | Push |
| 0.7 | 0.5, 0.9, 0.7 | Beats root 0.2: replace it |
| 0.1 | 0.5, 0.9, 0.7 | Does not beat root 0.5: ignore |

It feels backwards to use a min-heap to find the largest items, and that is the point to remember: you need fast access to the item you might throw away.

Cost: O(n log k) time and O(k) memory. With n = 1,000,000 and k = 10, that is far less work than the O(n log n) sort, and it works on a stream you can only read once.

### k-way merge

A search index is often split into shards, each returning its own top results already sorted. To get the global top k, put the best remaining result from each shard in a heap; pop the best overall, then push the next result from the shard it came from. Only about k items are ever read.

### Priority queues

A priority queue returns the highest-priority item first. Push tuples such as `(priority, counter, item)`: tuples compare element by element, the counter breaks ties in arrival order, and the item itself is never compared.

## Build it from scratch

[heaps_topk.py](heaps_topk.py), tested in [test_heaps_topk.py](test_heaps_topk.py).

`MinHeap` implements push and pop directly on a list. Popping, the harder half:

```python
smallest = self._items[0]
last = self._items.pop()
if self._items:
    self._items[0] = last
    i, size = 0, len(self._items)
    while True:
        left, right, least = 2 * i + 1, 2 * i + 2, i
        if left < size and self._items[left] < self._items[least]:
            least = left
        if right < size and self._items[right] < self._items[least]:
            least = right
        if least == i:
            break
        self._items[i], self._items[least] = self._items[least], self._items[i]
        i = least
return smallest
```

One test runs 300 random pushes and pops and checks the parent rule across the whole list after each one. Testing the invariant, not just the outputs, is how you gain confidence in a data structure.

`top_k` is the table above in code, using the standard library's heap:

```python
for item in scores:
    if len(heap) < k:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)
return sorted(heap, reverse=True)
```

`merge_ranked` is the shard merge. Its test wraps each shard in a list that counts reads and asserts that fewer than 40 of 40,000 items are touched to produce a top 5.

## In production

- `heapq` provides `heappush`, `heappop`, `heapreplace`, `heapify`, `nlargest`, `nsmallest` and `merge`. It is a min-heap only; negate numbers for a max-heap.
- For arrays of scores, `np.argpartition` (lesson 1.8) finds the top k in O(n) and is much faster than a Python heap. Use the heap when scores arrive one at a time or do not fit in an array.
- Distributed search engines do exactly `merge_ranked`: each shard returns its top k and a coordinator merges them.
- Beam search keeps the best `b` partial sequences at each step, a top-k over candidates.
- For small k relative to n, a heap. For k close to n, just sort.

## Pitfalls

- **Using a max-heap for top-k largest.** You would have to hold everything. Keep a min-heap of size k.
- **Assuming a heap is sorted.** Only the root is guaranteed. Iterating over the list does not give sorted order; pop repeatedly or sort the final k.
- **Pushing tuples whose later elements cannot be compared.** If two priorities tie, Python compares the next element and raises `TypeError` for dicts or custom objects. Add a counter.
- **Changing an item's priority in place.** The heap does not notice. Push a new entry and skip stale ones when popped, as Dijkstra's algorithm does.
- **Sorting everything to take ten.** Fine for small data, wasteful at scale.

## Exercises

See [exercises.md](exercises.md). Solutions: [heaps_topk_solutions.py](heaps_topk_solutions.py).

## Quiz

1. In the array form, where are the children of index 5, and where is its parent?
2. What is guaranteed about the order of items in a min-heap?
3. Why a min-heap to find the k largest?
4. What is the time and memory cost of top-k over n items with a heap?
5. Why add a counter to priority-queue entries?

<details>
<summary>Answers</summary>

1. Children at 11 and 12; parent at 2.
2. Each parent is no larger than its children, so the root is the minimum. Nothing more.
3. Its root is the smallest of the current best k, which is the one to compare against and evict.
4. O(n log k) time, O(k) memory.
5. To break ties without comparing the items, and to keep equal priorities in arrival order.

</details>

## Interview questions

1. **Find the k largest elements in a stream.** A min-heap of size k; explain why not a max-heap and give the complexity.
2. **Merge k sorted lists.** A heap of each list's current head: O(n log k).
3. **Find the median of a stream.** Two heaps, a max-heap for the lower half and a min-heap for the upper, kept balanced.
4. **How does a heap differ from a binary search tree?** A heap orders parents against children only, gives O(1) minimum and O(log n) insert, and cannot search efficiently; a BST supports ordered search and range queries.
5. **Your retriever scores a million documents per query. How do you return the top ten efficiently?** Avoid scoring all of them if possible (an index); otherwise a size-k heap or `argpartition`; across shards, a k-way merge.
