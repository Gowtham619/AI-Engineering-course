"""Lesson 1.1: the parts of core Python that AI code leans on every day."""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator
from itertools import islice
from typing import TypeVar

T = TypeVar("T")
K = TypeVar("K", bound=Hashable)


# --- Generators: lazy pipelines -------------------------------------------------

def chunk_words(words: Iterable[str], size: int, overlap: int = 0) -> Iterator[list[str]]:
    """Yield lists of `size` words; consecutive chunks share `overlap` words.

    Works on any iterable, including one too large to hold in memory, because
    it only ever keeps one chunk.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    buffer: list[str] = []
    fresh = 0  # words added since the last yield
    for word in words:
        buffer.append(word)
        fresh += 1
        if len(buffer) == size:
            yield list(buffer)
            buffer = buffer[size - overlap:]
            fresh = 0
    if fresh:
        yield buffer


def batched(items: Iterable[T], n: int) -> Iterator[list[T]]:
    """Yield lists of up to n items. (Python 3.12 has itertools.batched.)"""
    if n <= 0:
        raise ValueError("n must be positive")
    iterator = iter(items)
    while batch := list(islice(iterator, n)):
        yield batch


# --- Collections ----------------------------------------------------------------

def word_counts(text: str) -> Counter[str]:
    return Counter(text.lower().split())


def group_by(items: Iterable[T], key: Callable[[T], K]) -> dict[K, list[T]]:
    groups: defaultdict[K, list[T]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return dict(groups)


# --- Context managers -----------------------------------------------------------

class Timer:
    """Measure a block of code:

        with Timer() as t:
            work()
        print(t.elapsed)
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self.elapsed = 0.0

    def __enter__(self) -> Timer:
        self._start = self._clock()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.elapsed = self._clock() - self._start
        return False  # do not swallow exceptions


# --- The data model: making your objects behave like built-ins ---------------------

class Vector:
    """A small immutable vector that supports len(), iteration, ==, +, * and @."""

    def __init__(self, *components: float) -> None:
        self._components = tuple(float(c) for c in components)

    def __repr__(self) -> str:
        return f"Vector({', '.join(f'{c:g}' for c in self._components)})"

    def __len__(self) -> int:
        return len(self._components)

    def __iter__(self) -> Iterator[float]:
        return iter(self._components)

    def __getitem__(self, index: int) -> float:
        return self._components[index]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vector) and self._components == other._components

    def __hash__(self) -> int:
        return hash(self._components)

    def _check(self, other: Vector) -> None:
        if len(self) != len(other):
            raise ValueError("vectors must have the same length")

    def __add__(self, other: Vector) -> Vector:
        self._check(other)
        return Vector(*(a + b for a, b in zip(self, other)))

    def __mul__(self, scalar: float) -> Vector:
        return Vector(*(a * scalar for a in self))

    __rmul__ = __mul__  # so 2 * v works as well as v * 2

    def __matmul__(self, other: Vector) -> float:
        """Dot product: v @ w."""
        self._check(other)
        return sum(a * b for a, b in zip(self, other))

    def __abs__(self) -> float:
        """Length (Euclidean norm): abs(v)."""
        return math.sqrt(self @ self)
