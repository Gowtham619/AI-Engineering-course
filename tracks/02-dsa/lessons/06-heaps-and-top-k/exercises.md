# Exercises: 2.6 Heaps and top-k

Solutions are in [heaps_topk_solutions.py](heaps_topk_solutions.py). You may use `heapq`.

## 1. k-th largest

Write `kth_largest(numbers, k)` using a min-heap of size `k`. Which element of the heap is the answer, and why?

## 2. Running median

Write a class `RunningMedian` with `add(number)` and `median()`, both efficient on a long stream. Use two heaps: a max-heap for the smaller half of the numbers and a min-heap for the larger half, kept within one element of each other in size. `heapq` has no max-heap, so store negated values.

Check it against `statistics.median` after every insertion on random input.

## 3. Most common words

Write `most_common_words(words, k)` returning the `k` most frequent words, with ties broken alphabetically. Hint: `heapq.nsmallest` with a key of `(-count, word)`.

## 4. k closest points

Given 2D points, write `k_closest(points, k)` returning the `k` nearest the origin, nearest first. This time you want the k *smallest* distances, so which kind of heap holds the candidates? Why can you compare squared distances and skip the square root?

<details>
<summary>Answer</summary>

A max-heap of size k (negated distances), so the root is the farthest of the current best and the one to evict. The square root is increasing, so it does not change which distance is smaller.

</details>

## 5. Heapify in linear time

Building a heap by pushing `n` items costs O(n log n). `heapq.heapify` does it in O(n) by sifting down from the last parent to the root. Add a `heapify` class method to the lesson's `MinHeap` that works this way, and test that the parent rule holds afterwards (no reference solution; the lesson's invariant test is your check). Why is it O(n) and not O(n log n)?

<details>
<summary>Answer</summary>

Most nodes are near the bottom and sift down only a short distance: half the nodes are leaves and move zero levels, a quarter move at most one, and so on. The total is bounded by about 2n.

</details>

## 6. Stretch: top-k with a deadline

Write a function that consumes an iterator of `(score, id)` pairs and a time budget, and returns the best `k` seen when either the stream ends or the budget runs out. Inject the clock. This "anytime" behaviour is how retrieval systems keep latency bounded.
