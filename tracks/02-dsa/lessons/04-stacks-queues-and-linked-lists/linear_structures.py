"""Lesson 2.4: stacks, queues and linked lists."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

# --- Stacks: last in, first out ----------------------------------------------------

PAIRS = {")": "(", "]": "[", "}": "{"}


def valid_brackets(text: str) -> bool:
    """Are all brackets closed in the right order? Other characters are ignored.

    Push each opener. A closer must match the most recent unclosed opener,
    which is exactly what is on top of the stack.
    """
    stack: list[str] = []
    for char in text:
        if char in PAIRS.values():
            stack.append(char)
        elif char in PAIRS:
            if not stack or stack.pop() != PAIRS[char]:
                return False
    return not stack


def evaluate_rpn(tokens: Sequence[str]) -> float:
    """Evaluate reverse Polish notation: ["2", "3", "+", "4", "*"] is (2 + 3) * 4."""
    operations = {"+": lambda a, b: a + b, "-": lambda a, b: a - b,
                  "*": lambda a, b: a * b, "/": lambda a, b: a / b}
    stack: list[float] = []
    for token in tokens:
        if token in operations:
            if len(stack) < 2:
                raise ValueError("not enough operands")
            b, a = stack.pop(), stack.pop()
            stack.append(operations[token](a, b))
        else:
            stack.append(float(token))
    if len(stack) != 1:
        raise ValueError("malformed expression")
    return stack[0]


def next_greater(numbers: Sequence[float]) -> list[float | None]:
    """For each number, the first larger number to its right, or None.

    A monotonic stack: it holds indices still waiting for an answer, and their
    values only decrease from bottom to top. Each index is pushed and popped
    once, so this is O(n), not O(n^2).
    """
    result: list[float | None] = [None] * len(numbers)
    waiting: list[int] = []
    for i, number in enumerate(numbers):
        while waiting and numbers[waiting[-1]] < number:
            result[waiting.pop()] = number
        waiting.append(i)
    return result


class MinStack:
    """A stack that also reports its minimum in O(1).

    Each entry stores the minimum of everything at or below it.
    """

    def __init__(self) -> None:
        self._items: list[tuple[float, float]] = []  # (value, minimum so far)

    def push(self, value: float) -> None:
        minimum = min(value, self._items[-1][1]) if self._items else value
        self._items.append((value, minimum))

    def pop(self) -> float:
        return self._items.pop()[0]

    def minimum(self) -> float:
        return self._items[-1][1]

    def __len__(self) -> int:
        return len(self._items)


# --- Queues: first in, first out ---------------------------------------------------

class RecentWindow:
    """Keep only the most recent `size` items, such as the last N chat messages.

    deque(maxlen=...) drops the oldest item automatically, in O(1). Removing
    from the front of a list is O(n), because every other item shifts.
    """

    def __init__(self, size: int) -> None:
        self._items: deque[Any] = deque(maxlen=size)

    def add(self, item: Any) -> None:
        self._items.append(item)

    def items(self) -> list[Any]:
        return list(self._items)


# --- Linked lists --------------------------------------------------------------------

@dataclass
class Node:
    value: Any
    next: Node | None = None


def from_list(values: Iterable[Any]) -> Node | None:
    head: Node | None = None
    tail: Node | None = None
    for value in values:
        node = Node(value)
        if tail is None:
            head = node
        else:
            tail.next = node
        tail = node
    return head


def to_list(head: Node | None) -> list[Any]:
    values = []
    while head:
        values.append(head.value)
        head = head.next
    return values


def reverse(head: Node | None) -> Node | None:
    """Reverse in place by turning each `next` pointer around. O(n) time, O(1) space."""
    previous: Node | None = None
    while head:
        following = head.next   # remember the rest
        head.next = previous    # point backwards
        previous = head
        head = following
    return previous


def middle(head: Node | None) -> Node | None:
    """Slow moves one step while fast moves two; when fast ends, slow is halfway."""
    slow = fast = head
    while fast and fast.next:
        slow = slow.next  # type: ignore[union-attr]
        fast = fast.next.next
    return slow


def has_cycle(head: Node | None) -> bool:
    """Floyd's algorithm: if there is a loop, the fast pointer laps the slow one."""
    slow = fast = head
    while fast and fast.next:
        slow = slow.next  # type: ignore[union-attr]
        fast = fast.next.next
        if slow is fast:
            return True
    return False


def merge_sorted_lists(a: Node | None, b: Node | None) -> Node | None:
    """Merge two sorted lists by relinking nodes. A dummy head avoids special cases."""
    dummy = tail = Node(None)
    while a and b:
        if a.value <= b.value:
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next
    tail.next = a or b
    return dummy.next
