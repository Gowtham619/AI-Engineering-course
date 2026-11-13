# 2.1 Complexity analysis

**Time:** about 2 hours. **Prerequisites:** Track 1.

**After this lesson you can:**

- State the time and space complexity of a piece of code in Big-O notation
- Recognise the common growth rates and what they mean at scale
- Explain amortized cost, using `list.append` as the example
- Measure growth empirically instead of guessing

## Why it matters

Complexity analysis is the language of every technical interview: whatever you write, the next question is "what is the complexity, and can you do better?" It is also a daily engineering tool. Whether a retrieval step compares a query with every document or with a few hundred decides whether your system serves a thousand documents or a hundred million. This lesson gives you the vocabulary the rest of the track uses.

## Concept

### Big-O in one paragraph

Big-O describes how the work grows as the input grows, ignoring constants and smaller terms. An algorithm that does `3n² + 10n + 7` operations is O(n²): for large `n` only the `n²` term matters, and the 3 depends on the machine. It answers "what happens when the input is ten times bigger?", not "how many milliseconds?".

### The growth rates you need

| Big-O | Name | 10× more input costs | Example |
|---|---|---|---|
| O(1) | Constant | The same | Dictionary lookup, `list.append` |
| O(log n) | Logarithmic | One more step or so | Binary search |
| O(n) | Linear | 10× | Scanning a list |
| O(n log n) | Linearithmic | A bit over 10× | Sorting |
| O(n²) | Quadratic | 100× | Comparing every pair |
| O(2ⁿ) | Exponential | Hopeless | Trying every subset |

To make that concrete, at a million items: a logarithmic algorithm does about 20 steps, a linear one a million, a quadratic one a trillion.

### How to read code

- A loop over `n` items is O(n). Two nested loops over the same data are O(n²).
- Consecutive steps add, and the largest wins: O(n) followed by O(n²) is O(n²).
- A loop that halves the remaining work each time is O(log n).
- Hidden costs count. `x in some_list` is itself a loop, so doing it inside a loop is O(n²). Slicing, `sorted`, `min`, `sum` and string concatenation in a loop are all O(n) each time.

### Space

Space complexity counts extra memory beyond the input. Checking for duplicates with a set is O(n) time and O(n) space; comparing every pair is O(n²) time and O(1) space. Trading memory for time like this is the most common optimization there is, and you will make that trade constantly: caches, indexes and precomputed embeddings are all memory spent to save time.

### Best, worst and average

Linear search takes 1 comparison if the target is first and `n` if it is last or absent. Unless stated otherwise, Big-O means the worst case. Dictionary operations are O(1) *on average*; lesson 2.3 shows what the worst case looks like.

### Amortized cost

`list.append` is usually instant, but occasionally the list is full and Python must allocate a bigger block and copy everything across, which is O(n). Because the capacity doubles each time, those expensive copies are rare enough that the *average* cost per append stays constant. That average over a sequence of operations is the amortized cost.

Worked through for 8 appends starting from capacity 1: copies happen when the size reaches 1, 2 and 4, costing 1 + 2 + 4 = 7 element copies in total, which is less than 2 × 8. In general `n` appends cost fewer than `2n` copies.

## Build it from scratch

[complexity.py](complexity.py) makes these ideas measurable. Run it:

```bash
uv run python tracks/02-dsa/lessons/01-complexity-analysis/complexity.py
```

```
has_duplicate_quadratic    ratios when n doubles: [4.0, 4.0, 3.9]
has_duplicate_linear       ratios when n doubles: [2.1, 1.9, 2.1]

searching 1,000,000 sorted items for the last one:
  linear search: 1,000,000 comparisons
  binary search: 20 comparisons
```

The first half is the **doubling test**: time a function at sizes `n`, `2n`, `4n` and look at the ratios. A ratio near 2 means linear, near 4 quadratic, near 8 cubic, near 1 constant or logarithmic. It is the fastest way to check a complexity claim about code you did not write.

The search functions count comparisons instead of measuring time, which makes the result exact and the tests deterministic:

```python
def binary_search(items, target):
    lo, hi, comparisons = 0, len(items) - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        comparisons += 1
        ...
```

`DynamicArray` reimplements a growable list and counts element copies; the test asserts that `n` appends never copy more than `2n` elements.

## In production

- Know the costs of the built-ins: `list` index and append O(1), insert or delete at the front O(n); `dict` and `set` lookup O(1) average; `sorted` O(n log n); `x in list` O(n); `heapq` push and pop O(log n).
- Big-O ignores constants, and constants are real. A vectorized O(n) NumPy scan beats a pure-Python O(log n) structure up to surprisingly large `n`. Measure before replacing simple code.
- For AI systems the dominant cost is often not CPU but tokens and network calls. The same reasoning applies: a conversation that re-sends its history costs O(n²) tokens in the number of turns (lesson 0.4).
- Profile before optimizing: `cProfile` and `py-spy` show where the time actually goes.

## Pitfalls

- **Hidden linear operations inside loops**: `in` on a list, slicing, `list.pop(0)`, `str +=`. This is the most common cause of accidental O(n²).
- **Optimizing without measuring.** The slow part is rarely where you think.
- **Confusing Big-O with speed.** O(n) with a large constant can lose to O(n²) on the small inputs you actually have.
- **Forgetting space.** An O(n) time solution that needs O(n²) memory will fail first.
- **Quoting average-case complexity for a worst-case question**, or the reverse. Say which you mean.

## Exercises

See [exercises.md](exercises.md). Solutions: [complexity_solutions.py](complexity_solutions.py).

## Quiz

1. An algorithm takes 1 second on 1,000 items and is O(n²). Roughly how long on 10,000?
2. What is the complexity of `for x in a: if x in b: ...` when `b` is a list? When `b` is a set?
3. Why is binary search O(log n)?
4. What does "amortized O(1)" mean for `list.append`?
5. A doubling test gives ratios near 8. What is the complexity?

<details>
<summary>Answers</summary>

1. About 100 seconds: 10× the input, 100× the work.
2. O(n × m) with a list; O(n) with a set.
3. Each comparison halves the range that can contain the target, and you can halve `n` only about log₂ n times.
4. A single append can be O(n) when the list grows, but averaged over many appends the cost per append is constant.
5. Cubic, O(n³).

</details>

## Interview questions

1. **What is the time and space complexity of your solution?** Answer for the worst case, name the dominant term, and mention the trade-off you chose.
2. **Why is appending to a dynamic array O(1) amortized?** Geometric growth: total copy work over `n` appends is a geometric series bounded by `2n`.
3. **When would you choose an O(n²) algorithm over an O(n log n) one?** Small inputs, simpler and less error-prone code, better constants or memory behaviour; measure to confirm.
4. **How would you find out why a function is slow?** Reproduce with realistic input, profile, apply the doubling test to the hot function, then fix the dominant term.
