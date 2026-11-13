# 2.8 Dynamic programming

**Time:** about 4 hours. **Prerequisites:** 2.1, 2.3.

**After this lesson you can:**

- Recognise a dynamic programming problem and define its subproblems
- Solve one top-down with memoization and bottom-up with a table
- Compute edit distance and longest common subsequence, and recover the solution, not just its size
- Explain the knapsack and Viterbi algorithms

## Why it matters

Dynamic programming (DP) has a reputation as the hardest interview topic. It is really one idea applied repeatedly, and this lesson teaches the idea rather than a list of tricks.

It also sits underneath text evaluation. Edit distance is how word error rate is computed for speech recognition and how spelling correction and fuzzy matching work. Longest common subsequence is the basis of ROUGE-L, a standard summarization metric, and of `diff`. Choosing which retrieved chunks to put in a limited context window is a knapsack problem. The Viterbi algorithm decodes the most likely sequence of hidden states, and its descendants appear in tokenizers, speech models and constrained decoding.

## Concept

### The one idea

Dynamic programming applies when a problem has two properties:

1. **Overlapping subproblems.** A recursive solution solves the same smaller problems again and again.
2. **Optimal substructure.** The best answer to the problem can be assembled from best answers to smaller problems.

Then: solve each subproblem once, store the answer, and reuse it.

Fibonacci shows the first property. `fib(5)` calls `fib(4)` and `fib(3)`; `fib(4)` calls `fib(3)` again; and so on. Lesson 2.1's exercise counted 21,891 calls for `fib(20)`. With stored answers there are 20 distinct subproblems.

### Two ways to write it

**Top-down (memoization):** write the natural recursion and cache the results. Easiest to get right, because the code mirrors the definition.

```python
@cache
def fib(k):
    return k if k < 2 else fib(k - 1) + fib(k - 2)
```

**Bottom-up (tabulation):** fill a table from the smallest subproblems up. No recursion, so no depth limit, and often less memory because old entries can be dropped.

### A recipe

1. **Define the subproblem in words.** "`ways[i]` is the number of ways to reach stair `i`." This is the whole difficulty; everything else follows.
2. **Write the recurrence**: how a subproblem's answer comes from smaller ones.
3. **Set the base cases.**
4. **Choose an order** that computes dependencies first.
5. **If the question asks for the solution itself**, not only its value, record the choices and walk back.

### Worked example: edit distance

How many single-character insertions, deletions or substitutions turn `kitten` into `sitting`?

Subproblem: `d[i][j]` is the distance between the first `i` characters of `a` and the first `j` characters of `b`.

Recurrence: look at the last characters.

- If they match, they cost nothing: `d[i][j] = d[i-1][j-1]`.
- Otherwise take the cheapest of three edits, each costing 1: delete from `a` (`d[i-1][j]`), insert into `a` (`d[i][j-1]`), or substitute (`d[i-1][j-1]`).

Base cases: turning a prefix into the empty string takes as many deletions as it has characters.

A smaller table, for `cat` → `cut`:

|   | "" | c | u | t |
|---|---|---|---|---|
| "" | 0 | 1 | 2 | 3 |
| c | 1 | 0 | 1 | 2 |
| a | 2 | 1 | 1 | 2 |
| t | 3 | 2 | 2 | 1 |

The answer is the bottom-right cell: 1 (substitute `a` with `u`). Each cell needs only the cells above, to the left, and diagonally up-left. For `kitten` → `sitting` the answer is 3.

The same code works on lists of words instead of characters, which is how word error rate is computed.

### The family of problems

| Shape | Subproblem | Examples |
|---|---|---|
| One sequence | Best answer for the first `i` items | Stairs, coin change, longest increasing subsequence |
| Two sequences | Best answer for the first `i` of one and first `j` of the other | Edit distance, longest common subsequence |
| Items and a budget | Best value using the first `i` items with budget `b` | Knapsack, context packing |
| Steps and states | Best path ending in state `s` at step `t` | Viterbi |

### Why greedy is not enough

Greedy algorithms take the locally best choice and never reconsider. With coins of 1, 3 and 4 and a target of 6, greedy takes 4, then 1, then 1: three coins. The best is 3 + 3: two. DP considers every way of making each smaller amount, so it finds it. When a greedy rule cannot be proven correct, suspect DP.

## Build it from scratch

[dynamic_programming.py](dynamic_programming.py), tested in [test_dynamic_programming.py](test_dynamic_programming.py).

Edit distance is the table above in code:

```python
for i in range(1, rows):
    for j in range(1, cols):
        if a[i - 1] == b[j - 1]:
            d[i][j] = d[i - 1][j - 1]
        else:
            d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
```

`longest_common_subsequence` shows step 5 of the recipe. After filling the table of lengths, it walks back from the corner, following the choices that produced each cell, to recover the subsequence itself. For "the cat sat on the mat" and "the cat lay on a mat" it returns `the cat on mat`.

`knapsack` frames context packing. Four retrieved chunks, as (tokens, relevance), and room for 500 tokens:

| Chunk | Tokens | Relevance |
|---|---|---|
| 0 | 400 | 0.9 |
| 1 | 250 | 0.6 |
| 2 | 250 | 0.5 |
| 3 | 150 | 0.1 |

Greedy takes the most relevant chunk first (0.9), which uses 400 tokens, and nothing else fits. The DP finds chunks 1 and 2: 500 tokens for a total of 1.1. The test checks the result against brute force over all 16 subsets.

`viterbi` finds the most probable sequence of hidden states. The test uses the textbook example: a patient is `Healthy` or has a `Fever`, and you observe only `normal`, `cold`, `dizzy` on three days. The most likely explanation is Healthy, Healthy, Fever, with probability 0.01512, and the test confirms it by enumerating all eight possible sequences.

## In production

- `functools.cache` memoizes any pure function with hashable arguments.
- Use libraries for the standard metrics: `rapidfuzz` for edit distance, `jiwer` for word error rate, `rouge-score` for ROUGE. Know what they compute.
- Edit distance is O(n × m) in time and memory. For long texts keep only two rows of the table, or use a banded variant.
- Real context packing rarely needs exact knapsack: relevance scores are noisy, order matters, and chunks overlap. A greedy fill by relevance per token is the usual choice. The DP is worth knowing as the exact baseline.
- Beam search is an approximate cousin of Viterbi used when the state space is too large to keep every state, as in text generation.

## Pitfalls

- **Starting with code.** Write the subproblem definition as a sentence first. If you cannot, you are not ready to code.
- **Off-by-one between table and sequence indices.** Row `i` usually means "the first `i` items", so it compares `a[i - 1]`.
- **Wrong base cases.** Most wrong DP answers trace back to the first row and column.
- **A mutable default or shared row** such as `[[0] * cols] * rows`, which creates one row referenced many times.
- **Memoizing a function with unhashable or huge arguments.** Pass indices, not slices.
- **Deep recursion** in top-down solutions. Switch to bottom-up for large inputs.
- **Forgetting to ask whether the value or the solution is wanted.** Recovering the solution needs the table, not just the last row.

## Exercises

See [exercises.md](exercises.md). Solutions: [dynamic_programming_solutions.py](dynamic_programming_solutions.py).

## Quiz

1. What two properties make a problem suitable for dynamic programming?
2. What is the difference between memoization and tabulation?
3. In edit distance, what does `d[i][j]` mean?
4. What are the three options when the last characters differ?
5. Give an example where a greedy choice fails.
6. How do you recover the actual solution after filling a table?

<details>
<summary>Answers</summary>

1. Overlapping subproblems and optimal substructure.
2. Memoization caches a recursive function's results on demand; tabulation fills a table iteratively from the smallest subproblems.
3. The edit distance between the first `i` items of `a` and the first `j` items of `b`.
4. Delete, insert or substitute, each adding 1 to a neighbouring cell's value.
5. Coins 1, 3, 4 for amount 6: greedy gives three coins, the optimum is two.
6. Walk back from the final cell, at each step following the choice that produced its value.

</details>

## Interview questions

1. **How do you approach a DP problem?** State the subproblem, the recurrence, the base cases and the order; start top-down, then optimize.
2. **Compute the edit distance between two strings.** The table, its recurrence, O(n × m) time, and the two-row space optimization.
3. **Longest common subsequence versus longest common substring?** A subsequence need not be contiguous; a substring must be. Different recurrences.
4. **What is the 0/1 knapsack problem and its complexity?** O(items × budget), pseudo-polynomial; contrast with the fractional version, which greedy solves.
5. **How is ROUGE-L or word error rate computed?** LCS of word sequences turned into precision, recall and F1; word-level edit distance divided by reference length.
6. **You have 20 retrieved chunks and room for 2,000 tokens. How do you choose?** Exact: knapsack on (tokens, relevance). Practical: greedy by relevance or relevance per token, with deduplication and diversity; explain why exactness is rarely worth it.
