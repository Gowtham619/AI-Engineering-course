"""Lesson 1.4: type hints. This file passes `mypy --strict`."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Generic, Literal, TypedDict, TypeVar

T = TypeVar("T")
U = TypeVar("U")

# --- Literal and TypedDict: precise types for dictionaries and string constants ----

Role = Literal["user", "assistant"]


class Message(TypedDict):
    role: Role
    content: str


def to_role(value: str) -> Role:
    """Convert an arbitrary string to a Role, or fail.

    Returning `value` itself would not type-check: comparing a str with ==
    does not convince the checker that it is one of the literals.
    """
    if value == "user":
        return "user"
    if value == "assistant":
        return "assistant"
    raise ValueError(f"not a role: {value!r}")


def total_tokens(messages: Sequence[Message], count: Callable[[str], int]) -> int:
    """`count` is any function from str to int."""
    return sum(count(m["content"]) for m in messages)


# --- Optional values and narrowing -------------------------------------------------

def first(items: Sequence[T], default: T | None = None) -> T | None:
    return items[0] if items else default


def shout(text: str | None) -> str:
    if text is None:  # after this check the checker treats text as str
        return ""
    return text.upper()


# --- Generics: one implementation, many types --------------------------------------

def map_list(items: Iterable[T], fn: Callable[[T], U]) -> list[U]:
    return [fn(item) for item in items]


class Stack(Generic[T]):
    def __init__(self) -> None:
        self._items: list[T] = []

    def push(self, item: T) -> None:
        self._items.append(item)

    def pop(self) -> T:
        if not self._items:
            raise IndexError("pop from empty stack")
        return self._items.pop()

    def __len__(self) -> int:
        return len(self._items)


# --- A Result type: errors as values -------------------------------------------------

@dataclass(frozen=True)
class Ok(Generic[T]):
    value: T


@dataclass(frozen=True)
class Err:
    error: str


def safe_divide(a: float, b: float) -> Ok[float] | Err:
    if b == 0:
        return Err("division by zero")
    return Ok(a / b)


def describe(result: Ok[float] | Err) -> str:
    if isinstance(result, Ok):
        return f"result: {result.value:g}"  # narrowed to Ok[float]
    return f"failed: {result.error}"       # narrowed to Err
