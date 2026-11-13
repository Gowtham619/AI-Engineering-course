"""Solutions to the coding exercises for lesson 2.8."""
from __future__ import annotations

from collections.abc import Sequence

from dynamic_programming import edit_distance, longest_common_subsequence


def max_subarray(numbers: Sequence[float]) -> float:
    """Exercise 1 (Kadane): the largest sum of any non-empty contiguous run.

    best_here is the best run ending at the current number: either extend the
    previous run or start again from here.
    """
    best = best_here = numbers[0]
    for number in numbers[1:]:
        best_here = max(number, best_here + number)
        best = max(best, best_here)
    return best


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Exercise 2: word-level edit distance divided by the reference length.

    The standard metric for speech recognition.
    """
    ref_words = reference.split()
    if not ref_words:
        raise ValueError("reference must not be empty")
    return edit_distance(ref_words, hypothesis.split()) / len(ref_words)


def rouge_l(reference: str, candidate: str) -> float:
    """Exercise 3: ROUGE-L F1, a summary metric based on the longest common
    subsequence of words."""
    ref_words, cand_words = reference.split(), candidate.split()
    overlap = len(longest_common_subsequence(ref_words, cand_words))
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(cand_words), overlap / len(ref_words)
    return 2 * precision * recall / (precision + recall)


def can_segment(text: str, vocabulary: set[str]) -> list[str] | None:
    """Exercise 4: split text into vocabulary words, or None if impossible.

    split_at[i] is the start of a word that ends at i, if text[:i] can be
    segmented. Tokenizers face the same problem.
    """
    split_at: list[int | None] = [0] + [None] * len(text)
    for end in range(1, len(text) + 1):
        for start in range(end):
            if split_at[start] is not None and text[start:end] in vocabulary:
                split_at[end] = start
                break
    if split_at[len(text)] is None:
        return None
    words = []
    end = len(text)
    while end > 0:
        start = split_at[end]
        words.append(text[start:end])
        end = start  # type: ignore[assignment]
    return words[::-1]


def longest_increasing_subsequence(numbers: Sequence[float]) -> int:
    """Exercise 5: length of the longest strictly increasing subsequence. O(n^2)."""
    if not numbers:
        return 0
    longest = [1] * len(numbers)  # longest[i]: best subsequence ending at i
    for i in range(1, len(numbers)):
        for j in range(i):
            if numbers[j] < numbers[i]:
                longest[i] = max(longest[i], longest[j] + 1)
    return max(longest)
