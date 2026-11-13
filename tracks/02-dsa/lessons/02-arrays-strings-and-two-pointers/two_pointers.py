"""Lesson 2.2: two pointers, sliding windows and merging."""
from __future__ import annotations

from collections.abc import Sequence


def reverse_in_place(items: list) -> None:
    """Two pointers moving towards each other. O(n) time, O(1) extra space."""
    left, right = 0, len(items) - 1
    while left < right:
        items[left], items[right] = items[right], items[left]
        left += 1
        right -= 1


def two_sum_sorted(numbers: Sequence[int], target: int) -> tuple[int, int] | None:
    """Indices of two numbers in a sorted sequence that add up to target. O(n).

    If the sum is too small, only moving the left pointer can raise it; if too
    large, only moving the right pointer can lower it. So one pointer always
    moves and no valid pair is skipped.
    """
    left, right = 0, len(numbers) - 1
    while left < right:
        total = numbers[left] + numbers[right]
        if total == target:
            return left, right
        if total < target:
            left += 1
        else:
            right -= 1
    return None


def merge_sorted(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Merge two sorted sequences into one. One pointer per input. O(n + m)."""
    merged: list[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            merged.append(a[i])
            i += 1
        else:
            merged.append(b[j])
            j += 1
    merged.extend(a[i:])
    merged.extend(b[j:])
    return merged


def max_window_sum(numbers: Sequence[float], k: int) -> float:
    """Largest sum of any k consecutive numbers: a fixed-size sliding window.

    Slide by adding the number that enters and subtracting the one that
    leaves, instead of re-adding all k each time. O(n), not O(n * k).
    """
    if not 0 < k <= len(numbers):
        raise ValueError("need 0 < k <= len(numbers)")
    window = best = sum(numbers[:k])
    for i in range(k, len(numbers)):
        window += numbers[i] - numbers[i - k]
        best = max(best, window)
    return best


def longest_unique_substring(text: str) -> int:
    """Length of the longest stretch with no repeated character: a variable window.

    `start` only ever moves forward, so each character is visited at most twice.
    """
    last_seen: dict[str, int] = {}
    start = best = 0
    for end, char in enumerate(text):
        if char in last_seen and last_seen[char] >= start:
            start = last_seen[char] + 1  # jump past the earlier copy
        last_seen[char] = end
        best = max(best, end - start + 1)
    return best


def longest_window_within_budget(token_counts: Sequence[int], budget: int) -> tuple[int, int]:
    """The longest run of consecutive messages whose tokens fit in `budget`.

    Returns (start, end) so that token_counts[start:end] is the window.
    Grow the window on the right; when it is over budget, shrink from the left.
    """
    start = total = 0
    best = (0, 0)
    for end, count in enumerate(token_counts):
        total += count
        while total > budget:
            total -= token_counts[start]
            start += 1
        if end + 1 - start > best[1] - best[0]:
            best = (start, end + 1)
    return best
