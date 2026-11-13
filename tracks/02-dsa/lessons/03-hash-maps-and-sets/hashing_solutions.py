"""Solutions to the coding exercises for lesson 2.3."""
from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Sequence


def longest_consecutive(numbers: Sequence[int]) -> int:
    """Exercise 1: length of the longest run of consecutive integers. O(n).

    Only start counting from a number that begins a run (n - 1 is absent), so
    each number is visited a constant number of times.
    """
    present = set(numbers)
    best = 0
    for number in present:
        if number - 1 not in present:
            length = 1
            while number + length in present:
                length += 1
            best = max(best, length)
    return best


def top_k_frequent(items: Sequence[str], k: int) -> list[str]:
    """Exercise 2: the k most common items in O(n) with bucket sort.

    buckets[c] holds the items that occur exactly c times; a count can be at
    most len(items), so walk the buckets from the highest count down.
    """
    counts = Counter(items)
    buckets: list[list[str]] = [[] for _ in range(len(items) + 1)]
    for item, count in counts.items():
        buckets[count].append(item)
    result: list[str] = []
    for bucket in reversed(buckets):
        for item in sorted(bucket):  # sorted only to make ties deterministic
            if len(result) == k:
                return result
            result.append(item)
    return result


def is_isomorphic(a: str, b: str) -> bool:
    """Exercise 3: can a become b by replacing letters consistently, one-to-one?"""
    if len(a) != len(b):
        return False
    forward: dict[str, str] = {}
    backward: dict[str, str] = {}
    for x, y in zip(a, b):
        if forward.setdefault(x, y) != y or backward.setdefault(y, x) != x:
            return False
    return True


class PromptCache:
    """Exercise 4: cache model replies by a hash of everything that affects them."""

    def __init__(self, call: Callable[[str, str], str]) -> None:
        self._call = call  # (system, prompt) -> reply
        self._replies: dict[str, str] = {}
        self.hits = self.misses = 0

    @staticmethod
    def key(system: str, prompt: str) -> str:
        # A separator that cannot appear in either part keeps ("ab", "c") and
        # ("a", "bc") from producing the same key.
        return hashlib.sha256(f"{system}\x00{prompt}".encode()).hexdigest()

    def complete(self, system: str, prompt: str) -> str:
        key = self.key(system, prompt)
        if key in self._replies:
            self.hits += 1
        else:
            self.misses += 1
            self._replies[key] = self._call(system, prompt)
        return self._replies[key]
