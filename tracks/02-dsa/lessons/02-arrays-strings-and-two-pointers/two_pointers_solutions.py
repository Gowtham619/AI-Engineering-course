"""Solutions to the coding exercises for lesson 2.2."""
from __future__ import annotations

from collections.abc import Sequence


def is_palindrome(text: str) -> bool:
    """Exercise 1: ignore case and anything that is not a letter or digit."""
    left, right = 0, len(text) - 1
    while left < right:
        if not text[left].isalnum():
            left += 1
        elif not text[right].isalnum():
            right -= 1
        elif text[left].lower() != text[right].lower():
            return False
        else:
            left += 1
            right -= 1
    return True


def remove_duplicates_sorted(items: list[int]) -> int:
    """Exercise 2: keep one of each value at the front, in place; return how many.

    `write` marks where the next new value goes; `read` scans ahead.
    """
    if not items:
        return 0
    write = 1
    for read in range(1, len(items)):
        if items[read] != items[write - 1]:
            items[write] = items[read]
            write += 1
    return write


def three_sum(numbers: Sequence[int]) -> list[tuple[int, int, int]]:
    """Exercise 3: all unique triples that sum to zero. O(n^2): sort, then for each
    first number run the two-pointer search on the rest."""
    numbers = sorted(numbers)
    triples = []
    for i in range(len(numbers) - 2):
        if i > 0 and numbers[i] == numbers[i - 1]:
            continue  # same first number as last time: would repeat triples
        left, right = i + 1, len(numbers) - 1
        while left < right:
            total = numbers[i] + numbers[left] + numbers[right]
            if total < 0:
                left += 1
            elif total > 0:
                right -= 1
            else:
                triples.append((numbers[i], numbers[left], numbers[right]))
                left += 1
                while left < right and numbers[left] == numbers[left - 1]:
                    left += 1
    return triples


def min_window_with_sum(numbers: Sequence[int], target: int) -> int:
    """Exercise 4: length of the shortest run of positive numbers summing to at
    least target, or 0 if there is none."""
    start = total = 0
    best = len(numbers) + 1
    for end, number in enumerate(numbers):
        total += number
        while total >= target:
            best = min(best, end - start + 1)
            total -= numbers[start]
            start += 1
    return 0 if best > len(numbers) else best
