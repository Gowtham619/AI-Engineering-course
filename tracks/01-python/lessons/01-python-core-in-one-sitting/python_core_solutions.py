"""Solutions to the coding exercises for lesson 1.1."""
from __future__ import annotations

import os
from collections import Counter, deque
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import TypeVar

T = TypeVar("T")


def sliding_window(items: Iterable[T], n: int) -> Iterator[tuple[T, ...]]:
    """Exercise 1: every run of n consecutive items."""
    window: deque[T] = deque(maxlen=n)  # a full deque drops its oldest item on append
    for item in items:
        window.append(item)
        if len(window) == n:
            yield tuple(window)


def top_k_words(text: str, k: int, stop_words: frozenset[str] = frozenset()) -> list[tuple[str, int]]:
    """Exercise 2: the k most frequent words, ignoring case and stop words."""
    counts = Counter(w for w in text.lower().split() if w not in stop_words)
    return counts.most_common(k)


@contextmanager
def temp_env(name: str, value: str) -> Iterator[None]:
    """Exercise 3: set an environment variable for the duration of a with-block."""
    missing = object()
    old = os.environ.get(name, missing)
    os.environ[name] = value
    try:
        yield
    finally:  # runs even if the block raises
        if old is missing:
            del os.environ[name]
        else:
            os.environ[name] = old  # type: ignore[assignment]


def dedupe(items: Iterable[T]) -> list[T]:
    """Exercise 4: remove duplicates, keeping first occurrences in order."""
    return list(dict.fromkeys(items))  # dicts preserve insertion order
