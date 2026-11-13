"""Solutions to the coding exercises for lesson 2.1."""
from __future__ import annotations

from collections.abc import Sequence


def fib_naive(n: int) -> tuple[int, int]:
    """Exercise 2: (fib(n), number of calls). Exponential: about 1.6^n calls."""
    if n < 2:
        return n, 1
    a, calls_a = fib_naive(n - 1)
    b, calls_b = fib_naive(n - 2)
    return a + b, calls_a + calls_b + 1


def fib_memo(n: int, cache: dict[int, int] | None = None, counter: list[int] | None = None) -> tuple[int, int]:
    """Exercise 2: the same recursion with a cache: O(n) calls."""
    cache = {} if cache is None else cache
    counter = [0] if counter is None else counter
    counter[0] += 1
    if n < 2:
        return n, counter[0]
    if n not in cache:
        cache[n] = fib_memo(n - 1, cache, counter)[0] + fib_memo(n - 2, cache, counter)[0]
    return cache[n], counter[0]


class PrefixSums:
    """Exercise 3: O(n) once to build, then any range sum in O(1)."""

    def __init__(self, values: Sequence[float]) -> None:
        self._prefix = [0.0]
        for value in values:
            self._prefix.append(self._prefix[-1] + value)

    def range_sum(self, start: int, end: int) -> float:
        """Sum of values[start:end]."""
        return self._prefix[end] - self._prefix[start]


def common_items_fast(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Exercise 4: items in both, in a's order. O(n + m) instead of O(n * m)."""
    in_b = set(b)
    return [item for item in a if item in in_b]
