"""Solutions to the coding exercises for lesson 2.6."""
from __future__ import annotations

import heapq
from collections import Counter
from collections.abc import Sequence


def kth_largest(numbers: Sequence[float], k: int) -> float:
    """Exercise 1: the k-th largest number, with a min-heap of size k."""
    if not 0 < k <= len(numbers):
        raise ValueError("need 0 < k <= len(numbers)")
    heap = list(numbers[:k])
    heapq.heapify(heap)
    for number in numbers[k:]:
        if number > heap[0]:
            heapq.heapreplace(heap, number)
    return heap[0]  # the smallest of the k largest


class RunningMedian:
    """Exercise 2: the median of a stream, in O(log n) per number.

    `low` is a max-heap of the smaller half (stored negated) and `high` a
    min-heap of the larger half. Keeping their sizes within one of each other
    puts the median at the tops.
    """

    def __init__(self) -> None:
        self._low: list[float] = []   # negated values
        self._high: list[float] = []

    def add(self, number: float) -> None:
        heapq.heappush(self._low, -number)
        heapq.heappush(self._high, -heapq.heappop(self._low))  # largest of low moves up
        if len(self._high) > len(self._low):
            heapq.heappush(self._low, -heapq.heappop(self._high))

    def median(self) -> float:
        if not self._low:
            raise ValueError("no numbers yet")
        if len(self._low) > len(self._high):
            return -self._low[0]
        return (-self._low[0] + self._high[0]) / 2


def most_common_words(words: Sequence[str], k: int) -> list[str]:
    """Exercise 3: the k most frequent words; ties in alphabetical order."""
    counts = Counter(words)
    return [word for word, _ in heapq.nsmallest(k, counts.items(), key=lambda p: (-p[1], p[0]))]


def k_closest(points: Sequence[tuple[float, float]], k: int) -> list[tuple[float, float]]:
    """Exercise 4: the k points nearest the origin, nearest first.

    A max-heap of size k (distances negated) keeps the k smallest distances.
    """
    if k <= 0:
        return []
    heap: list[tuple[float, tuple[float, float]]] = []
    for point in points:
        distance = point[0] ** 2 + point[1] ** 2  # no need for the square root to compare
        if len(heap) < k:
            heapq.heappush(heap, (-distance, point))
        elif -distance > heap[0][0]:
            heapq.heapreplace(heap, (-distance, point))
    return [point for _, point in sorted(heap, reverse=True)]
