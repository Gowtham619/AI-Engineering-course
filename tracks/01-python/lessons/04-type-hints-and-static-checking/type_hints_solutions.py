"""Solutions to the coding exercises for lesson 1.4. Passes `mypy --strict`."""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import Generic, Literal, Protocol, TypedDict, TypeVar

T = TypeVar("T")
K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


# Exercise 1: annotate these functions (the bodies were given untyped).

def chunk(items: Sequence[T], size: int) -> list[Sequence[T]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def index_by(items: Iterable[V], key: Callable[[V], K]) -> dict[K, V]:
    return {key(item): item for item in items}


def find(items: Iterable[T], predicate: Callable[[T], bool]) -> T | None:
    for item in items:
        if predicate(item):
            return item
    return None


# Exercise 2: a typed tool call.

class ToolCall(TypedDict):
    name: str
    arguments: dict[str, object]


StopReason = Literal["end_turn", "max_tokens", "tool_use", "refusal"]


def should_continue(stop_reason: StopReason) -> bool:
    """An agent loop continues only when the model asked for a tool."""
    return stop_reason == "tool_use"


# Exercise 3: a generic cache with a typed loader.

class Cache(Generic[K, V]):
    def __init__(self, load: Callable[[K], V]) -> None:
        self._load = load
        self._values: dict[K, V] = {}
        self.misses = 0

    def get(self, key: K) -> V:
        if key not in self._values:
            self.misses += 1
            self._values[key] = self._load(key)
        return self._values[key]


# Exercise 4: a protocol for anything that can embed text.

class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


def embed_all(embedder: Embedder, texts: Iterable[str]) -> list[list[float]]:
    return [embedder.embed(text) for text in texts]
