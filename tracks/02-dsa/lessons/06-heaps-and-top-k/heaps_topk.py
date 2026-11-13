"""Lesson 2.6: a binary heap from scratch, and the top-k patterns built on it."""
from __future__ import annotations

import heapq
from collections.abc import Iterable, Sequence
from typing import Any


class MinHeap:
    """A binary min-heap stored in a list.

    The tree is implicit: the children of index i are at 2i + 1 and 2i + 2,
    and its parent is at (i - 1) // 2. The one rule is that a parent is never
    larger than its children, so the smallest item is always at index 0.
    """

    def __init__(self, items: Iterable[Any] = ()) -> None:
        self._items: list[Any] = []
        for item in items:
            self.push(item)

    def push(self, item: Any) -> None:
        """Add at the end, then swap upwards while smaller than the parent. O(log n)."""
        self._items.append(item)
        i = len(self._items) - 1
        while i > 0:
            parent = (i - 1) // 2
            if self._items[parent] <= self._items[i]:
                break
            self._items[parent], self._items[i] = self._items[i], self._items[parent]
            i = parent

    def pop(self) -> Any:
        """Remove the smallest: move the last item to the top, then swap it
        downwards with its smaller child until the rule holds. O(log n)."""
        if not self._items:
            raise IndexError("pop from empty heap")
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

    def peek(self) -> Any:
        return self._items[0]

    def __len__(self) -> int:
        return len(self._items)


def top_k(scores: Iterable[tuple[float, str]], k: int) -> list[tuple[float, str]]:
    """The k highest (score, id) pairs from a stream, best first.

    Keep a min-heap of the best k seen so far. Its root is the weakest of
    them, so a new item only has to beat the root to get in. O(n log k) time
    and O(k) memory, however long the stream is.
    """
    if k <= 0:
        return []
    heap: list[tuple[float, str]] = []
    for item in scores:
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)  # pop the weakest and push, in one step
    return sorted(heap, reverse=True)


def merge_ranked(lists: Sequence[Sequence[tuple[float, str]]], k: int) -> list[tuple[float, str]]:
    """Merge several result lists, each already sorted best first, into a global top k.

    A k-way merge: the heap holds one candidate per list, the best not yet
    taken from it. Only about k items are ever read, not all of them.
    """
    heap = [(-results[0][0], i, 0) for i, results in enumerate(lists) if results]
    heapq.heapify(heap)  # negate scores: heapq is a min-heap, we want the max
    merged: list[tuple[float, str]] = []
    while heap and len(merged) < k:
        _, list_index, position = heapq.heappop(heap)
        merged.append(lists[list_index][position])
        if position + 1 < len(lists[list_index]):
            next_score = lists[list_index][position + 1][0]
            heapq.heappush(heap, (-next_score, list_index, position + 1))
    return merged


class TaskQueue:
    """A priority queue: the lowest priority number runs first; ties run in
    the order they were added."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str]] = []
        self._counter = 0

    def add(self, task: str, priority: int) -> None:
        # The counter breaks ties, so equal priorities keep insertion order.
        heapq.heappush(self._heap, (priority, self._counter, task))
        self._counter += 1

    def next(self) -> str:
        return heapq.heappop(self._heap)[2]

    def __len__(self) -> int:
        return len(self._heap)
