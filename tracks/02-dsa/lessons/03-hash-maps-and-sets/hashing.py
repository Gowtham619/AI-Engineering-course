"""Lesson 2.3: a hash map from scratch, and the patterns built on hashing."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Hashable, Iterator, Sequence
from typing import Any


class HashMap:
    """A dictionary built from a list of buckets (separate chaining).

    A key's hash picks a bucket. Each bucket is a short list of (key, value)
    pairs. When the table gets crowded it doubles in size, which keeps buckets
    short and lookups O(1) on average.
    """

    def __init__(self, capacity: int = 8) -> None:
        self._buckets: list[list[tuple[Hashable, Any]]] = [[] for _ in range(capacity)]
        self._size = 0

    def _bucket(self, key: Hashable) -> list[tuple[Hashable, Any]]:
        return self._buckets[hash(key) % len(self._buckets)]

    def put(self, key: Hashable, value: Any) -> None:
        bucket = self._bucket(key)
        for i, (existing, _) in enumerate(bucket):
            if existing == key:
                bucket[i] = (key, value)  # overwrite
                return
        bucket.append((key, value))
        self._size += 1
        if self._size > 0.75 * len(self._buckets):  # load factor above 0.75: grow
            self._resize()

    def get(self, key: Hashable, default: Any = None) -> Any:
        for existing, value in self._bucket(key):
            if existing == key:
                return value
        return default

    def remove(self, key: Hashable) -> bool:
        bucket = self._bucket(key)
        for i, (existing, _) in enumerate(bucket):
            if existing == key:
                del bucket[i]
                self._size -= 1
                return True
        return False

    def _resize(self) -> None:
        old = self._buckets
        self._buckets = [[] for _ in range(2 * len(old))]
        for bucket in old:
            for key, value in bucket:
                self._bucket(key).append((key, value))  # every key moves to its new bucket

    def __contains__(self, key: Hashable) -> bool:
        return any(existing == key for existing, _ in self._bucket(key))

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[Hashable]:
        return (key for bucket in self._buckets for key, _ in bucket)

    @property
    def longest_bucket(self) -> int:
        return max(len(bucket) for bucket in self._buckets)


# --- Patterns ---------------------------------------------------------------------

def two_sum(numbers: Sequence[int], target: int) -> tuple[int, int] | None:
    """Indices of two numbers adding to target, in one pass over unsorted input.

    For each number, ask: have I already seen the number that completes it?
    """
    seen: dict[int, int] = {}  # value -> index
    for i, number in enumerate(numbers):
        if target - number in seen:
            return seen[target - number], i
        seen[number] = i
    return None


def group_anagrams(words: Sequence[str]) -> list[list[str]]:
    """Group words by a canonical key: the same letters in sorted order."""
    groups: defaultdict[str, list[str]] = defaultdict(list)
    for word in words:
        groups["".join(sorted(word))].append(word)
    return list(groups.values())


def count_subarrays_with_sum(numbers: Sequence[int], target: int) -> int:
    """How many contiguous runs add up to target. Works with negative numbers.

    If the running total is now S, any earlier point where it was S - target
    starts a run that sums to target. Count earlier totals in a dictionary.
    """
    totals_seen: defaultdict[int, int] = defaultdict(int)
    totals_seen[0] = 1  # the empty prefix
    running = count = 0
    for number in numbers:
        running += number
        count += totals_seen[running - target]
        totals_seen[running] += 1
    return count


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def dedupe_documents(documents: Sequence[str]) -> list[str]:
    """Drop documents that are the same after normalizing case and whitespace."""
    seen: set[str] = set()
    unique = []
    for document in documents:
        key = normalize(document)
        if key not in seen:
            seen.add(key)
            unique.append(document)
    return unique


class LRUCache:
    """A cache with a size limit that evicts the least recently used entry.

    OrderedDict remembers insertion order and can move a key to the end in
    O(1), so the first key is always the least recently used.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._items: OrderedDict[Hashable, Any] = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key: Hashable) -> Any:
        if key not in self._items:
            self.misses += 1
            return None
        self.hits += 1
        self._items.move_to_end(key)  # now the most recently used
        return self._items[key]

    def put(self, key: Hashable, value: Any) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)  # evict the oldest

    def __len__(self) -> int:
        return len(self._items)
