"""Solutions to the coding exercises for lesson 2.4."""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

CLOSERS = {"{": "}", "[": "]"}


def close_truncated_json(text: str) -> str:
    """Exercise 1: append what a cut-off JSON document needs to become complete.

    A stack of open brackets says what to close and in which order. Brackets
    inside strings do not count, so track whether we are inside one, and
    whether the previous character was a backslash.
    """
    stack: list[str] = []
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in CLOSERS:
            stack.append(char)
        elif char in CLOSERS.values():
            if not stack or CLOSERS[stack.pop()] != char:
                raise ValueError("mismatched brackets: not a truncated JSON document")
    suffix = '"' if in_string else ""
    return text + suffix + "".join(CLOSERS[opener] for opener in reversed(stack))


def days_until_warmer(temperatures: Sequence[float]) -> list[int]:
    """Exercise 2: for each day, how many days until a warmer one (0 if never)."""
    result = [0] * len(temperatures)
    waiting: list[int] = []
    for day, temperature in enumerate(temperatures):
        while waiting and temperatures[waiting[-1]] < temperature:
            earlier = waiting.pop()
            result[earlier] = day - earlier
        waiting.append(day)
    return result


class QueueFromStacks:
    """Exercise 3: a first-in-first-out queue using two stacks.

    Items are pushed onto `inbox`. To pop, if `outbox` is empty, pour the whole
    inbox into it, which reverses the order. Each item is moved once, so the
    cost is O(1) amortized.
    """

    def __init__(self) -> None:
        self._inbox: list[Any] = []
        self._outbox: list[Any] = []

    def push(self, item: Any) -> None:
        self._inbox.append(item)

    def pop(self) -> Any:
        if not self._outbox:
            while self._inbox:
                self._outbox.append(self._inbox.pop())
        if not self._outbox:
            raise IndexError("pop from empty queue")
        return self._outbox.pop()

    def __len__(self) -> int:
        return len(self._inbox) + len(self._outbox)


class _Entry:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: Hashable = None, value: Any = None) -> None:
        self.key, self.value = key, value
        self.prev: _Entry | None = None
        self.next: _Entry | None = None


class LinkedLRUCache:
    """Exercise 4: an LRU cache from a dictionary plus a doubly linked list.

    The dictionary finds an entry in O(1). The list keeps entries in order of
    use, and because each entry knows both neighbours it can be unlinked in
    O(1). Sentinel head and tail nodes remove every edge case.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._entries: dict[Hashable, _Entry] = {}
        self._head, self._tail = _Entry(), _Entry()  # head.next is the most recent
        self._head.next, self._tail.prev = self._tail, self._head

    def _unlink(self, entry: _Entry) -> None:
        entry.prev.next, entry.next.prev = entry.next, entry.prev  # type: ignore[union-attr]

    def _push_front(self, entry: _Entry) -> None:
        entry.prev, entry.next = self._head, self._head.next
        self._head.next.prev = entry  # type: ignore[union-attr]
        self._head.next = entry

    def get(self, key: Hashable) -> Any:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._unlink(entry)
        self._push_front(entry)
        return entry.value

    def put(self, key: Hashable, value: Any) -> None:
        if key in self._entries:
            entry = self._entries[key]
            entry.value = value
            self._unlink(entry)
        else:
            entry = self._entries[key] = _Entry(key, value)
        self._push_front(entry)
        if len(self._entries) > self.capacity:
            oldest = self._tail.prev
            self._unlink(oldest)  # type: ignore[arg-type]
            del self._entries[oldest.key]  # type: ignore[union-attr]

    def keys_by_recency(self) -> list[Hashable]:
        keys, entry = [], self._head.next
        while entry is not self._tail:
            keys.append(entry.key)  # type: ignore[union-attr]
            entry = entry.next  # type: ignore[union-attr]
        return keys
