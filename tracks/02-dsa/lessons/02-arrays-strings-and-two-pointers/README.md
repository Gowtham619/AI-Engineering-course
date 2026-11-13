# 2.2 Arrays, strings and two pointers

**Time:** about 3 hours. **Prerequisites:** 2.1.

**After this lesson you can:**

- Recognise when two pointers or a sliding window turns an O(n²) scan into O(n)
- Write fixed-size and variable-size sliding windows
- Merge sorted sequences
- Argue why a two-pointer algorithm does not miss the answer

## Why it matters

These three patterns solve a large share of array and string interview questions, and they recur throughout AI engineering. Trimming a conversation to fit a context window is a sliding window. Chunking a document with overlap is a sliding window. Combining ranked results from two retrievers, or from several index shards, is a merge of sorted lists. Posting-list intersection in a search engine (lesson 2.9) is the two-pointer merge.

## Concept

### The idea

The brute-force answer to "find a pair" or "find the best contiguous run" checks every pair of positions: O(n²). The patterns here keep two indices into the sequence and move them in a way that never needs to go back, so each element is visited a constant number of times: O(n).

### Pattern 1: pointers from both ends

Use when the input is sorted, or when you are comparing the start with the end.

Find two numbers in a sorted list that sum to 10: `[1, 3, 4, 6, 8, 11]`.

| left | right | sum | action |
|---|---|---|---|
| 1 | 11 | 12 | Too big: move right in |
| 1 | 8 | 9 | Too small: move left in |
| 3 | 8 | 11 | Too big: move right in |
| 3 | 6 | 9 | Too small: move left in |
| 4 | 6 | 10 | Found |

Why nothing is missed: when the sum is too big, the right number is too big even paired with the smallest remaining number, so no pair involving it can work, and it is safe to discard. The same holds in reverse. Being able to give that argument is what interviewers look for.

### Pattern 2: a fixed-size window

"The largest sum of any `k` consecutive numbers." Recomputing each window's sum is O(n × k). Instead, slide: add the element that enters, subtract the one that leaves.

```
[2, 1, 5, 1, 3, 2], k = 3
 2+1+5 = 8
   8 - 2 + 1 = 7
     7 - 1 + 3 = 9   <- best
       9 - 5 + 2 = 6
```

### Pattern 3: a variable-size window

"The longest run that satisfies a condition." Grow the window on the right one element at a time; whenever the condition breaks, shrink from the left until it holds again. Both ends only move forward, so the total work is O(n) even though there is a loop inside a loop.

```python
start = total = 0
for end, count in enumerate(token_counts):
    total += count
    while total > budget:          # over budget: shrink
        total -= token_counts[start]
        start += 1
    # here token_counts[start:end + 1] fits
```

This works when adding an element can only make the condition worse and removing one can only make it better: non-negative numbers against a budget, or "no repeated characters". With negative numbers it fails, and you need the prefix-sum technique from lesson 2.3.

### Pattern 4: merging

Two sorted sequences merge into one in O(n + m) with one pointer per sequence: repeatedly take the smaller front element. It is the core of merge sort and of every "combine sorted results" problem.

## Build it from scratch

[two_pointers.py](two_pointers.py) implements one function per pattern, tested in [test_two_pointers.py](test_two_pointers.py).

The one closest to real work is `longest_window_within_budget`: given the token count of each message in a conversation, find the longest run of consecutive messages that fits a budget.

```python
longest_window_within_budget([40, 10, 30, 20, 50, 5], 60)   # (1, 4): 10 + 30 + 20
```

`longest_unique_substring` shows a refinement: instead of shrinking one step at a time, it remembers where each character was last seen and jumps the start directly past the earlier copy.

```python
if char in last_seen and last_seen[char] >= start:
    start = last_seen[char] + 1
```

The check `>= start` matters: an old occurrence that is already outside the window must be ignored. The test case `"abba"` fails without it.

## In production

- `heapq.merge` merges any number of sorted iterables lazily; `bisect` and `sorted` cover most other needs. Write these by hand in interviews, use the library at work.
- Real context trimming is rarely "longest contiguous run": you usually keep the system prompt, the most recent turns, and a summary of the rest (lesson 10.3). The window is still the building block.
- For numeric arrays, a fixed window sum is `np.convolve` or a difference of cumulative sums, with no Python loop.

## Pitfalls

- **Using a sliding window on data with negative numbers.** The window's condition is no longer monotonic and the answer is wrong, silently.
- **Off-by-one errors in window bounds.** Decide whether `end` is inclusive and stick to it; half-open ranges `[start, end)` are the least error-prone.
- **Forgetting the leftovers when merging.** After one input runs out, the rest of the other must be appended.
- **Applying two pointers to unsorted input.** The discard argument depends on order. Sort first (O(n log n)) or use a hash map (lesson 2.3).
- **Skipping duplicates incorrectly** in problems that want unique results, such as three-sum.

## Exercises

See [exercises.md](exercises.md). Solutions: [two_pointers_solutions.py](two_pointers_solutions.py).

## Quiz

1. Why can the two-pointer pair search discard the right element when the sum is too big?
2. A variable window has a `while` loop inside a `for` loop. Why is it still O(n)?
3. When does a sliding window give wrong answers?
4. What is the complexity of merging two sorted lists of lengths `n` and `m`?

<details>
<summary>Answers</summary>

1. It is already too big with the smallest remaining number, so it cannot be part of any valid pair.
2. The start pointer only moves forward and at most `n` times in total, across all iterations.
3. When adding an element does not move the condition in one direction only, for example sums with negative numbers.
4. O(n + m).

</details>

## Interview questions

1. **Find two numbers that sum to a target.** Sorted input: two pointers, O(n) time, O(1) space. Unsorted: hash map, O(n) time and space. State both and the trade-off.
2. **Longest substring without repeating characters.** Variable window with a last-seen map; explain the jump and the `>= start` check.
3. **Merge k sorted lists.** Pairwise merging is O(nk); a heap of the k front elements gives O(n log k) (lesson 2.6).
4. **How would you fit a long chat history into a fixed context window?** Token counts per message, keep the system prompt and the newest messages within budget, summarize or drop the rest; mention that naive truncation can cut a tool call from its result.
