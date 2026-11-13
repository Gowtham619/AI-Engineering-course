"""Lesson 2.1: measuring how work grows with input size.

    uv run python tracks/02-dsa/lessons/01-complexity-analysis/complexity.py
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any


# --- Counting operations instead of timing them -----------------------------------

def linear_search(items: Sequence[int], target: int) -> tuple[int, int]:
    """Return (index or -1, number of comparisons). O(n)."""
    comparisons = 0
    for i, item in enumerate(items):
        comparisons += 1
        if item == target:
            return i, comparisons
    return -1, comparisons


def binary_search(items: Sequence[int], target: int) -> tuple[int, int]:
    """Return (index or -1, number of comparisons) in a sorted sequence. O(log n).

    Every step halves the range that can still contain the target.
    """
    lo, hi, comparisons = 0, len(items) - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        comparisons += 1
        if items[mid] == target:
            return mid, comparisons
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


def has_duplicate_quadratic(items: Sequence[Any]) -> bool:
    """Compare every pair: n(n-1)/2 comparisons. O(n^2) time, O(1) extra space."""
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i] == items[j]:
                return True
    return False


def has_duplicate_linear(items: Sequence[Any]) -> bool:
    """Remember what has been seen. O(n) time, O(n) extra space."""
    seen = set()
    for item in items:
        if item in seen:
            return True
        seen.add(item)
    return False


# --- Amortized cost: why list.append is O(1) on average ----------------------------

class DynamicArray:
    """A growable array like Python's list. When full, it doubles its capacity
    and copies everything across. `copies` counts those element copies."""

    def __init__(self) -> None:
        self._capacity = 1
        self._size = 0
        self._slots: list[Any] = [None]
        self.copies = 0

    def append(self, item: Any) -> None:
        if self._size == self._capacity:
            self._capacity *= 2
            new_slots = [None] * self._capacity
            for i in range(self._size):
                new_slots[i] = self._slots[i]
                self.copies += 1
            self._slots = new_slots
        self._slots[self._size] = item
        self._size += 1

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> Any:
        if not 0 <= index < self._size:
            raise IndexError(index)
        return self._slots[index]


# --- Measuring growth empirically ---------------------------------------------------

def best_time(fn: Callable[[Any], Any], arg: Any, repeats: int = 3) -> float:
    """The fastest of several runs: the least disturbed by other activity."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn(arg)
        best = min(best, time.perf_counter() - start)
    return best


def doubling_ratios(fn: Callable[[Any], Any], make_input: Callable[[int], Any],
                    sizes: Sequence[int]) -> list[float]:
    """How much slower fn gets each time n doubles.

    About 1 means constant or logarithmic, 2 linear, 4 quadratic, 8 cubic.
    """
    times = [best_time(fn, make_input(n)) for n in sizes]
    return [later / earlier for earlier, later in zip(times, times[1:])]


def main() -> None:
    sizes = [1_000, 2_000, 4_000, 8_000]
    unique = lambda n: list(range(n))  # no duplicates: the worst case for both
    for fn in (has_duplicate_quadratic, has_duplicate_linear):
        ratios = doubling_ratios(fn, unique, sizes)
        print(f"{fn.__name__:26} ratios when n doubles: {[round(r, 1) for r in ratios]}")

    n = 1_000_000
    items = range(n)
    print(f"\nsearching {n:,} sorted items for the last one:")
    print(f"  linear search: {linear_search(items, n - 1)[1]:,} comparisons")
    print(f"  binary search: {binary_search(items, n - 1)[1]} comparisons")


if __name__ == "__main__":
    main()
