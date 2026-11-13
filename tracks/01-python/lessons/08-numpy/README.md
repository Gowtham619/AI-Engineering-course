# 1.8 NumPy

**Time:** about 3 hours. **Prerequisites:** 1.1.

**After this lesson you can:**

- Read and reason about array shapes
- Replace Python loops with vectorized operations
- Apply the broadcasting rules, and predict the shape of a result
- Compute cosine similarity for every pair of vectors, top-k, and softmax

## Why it matters

Everything in machine learning is an array of numbers. An embedding is a vector, a batch of embeddings is a matrix, a model's weights are a pile of matrices, and a model's output is a vector of scores. NumPy is how Python handles them, and PyTorch (Track 4) copies its interface almost exactly: shapes, indexing, broadcasting and `axis` all carry over. Most bugs in ML code are shape bugs, so the skill to build here is thinking in shapes.

## Concept

### Arrays

A NumPy array is a grid of numbers of one type, stored in one contiguous block of memory. That is why it is fast: operations run in compiled code over the whole block, with no Python object per number.

```python
import numpy as np

x = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])
x.shape    # (2, 3): 2 rows, 3 columns
x.dtype    # float64
x.ndim     # 2
```

The **shape** is the most important fact about an array. Get in the habit of writing it in a comment next to every array: `# (n_docs, dim)`.

### Indexing

```python
x[0]         # first row            -> shape (3,)
x[:, 0]      # first column         -> shape (2,)
x[0, 1]      # one element          -> 2.0
x[:, 1:]     # all rows, cols 1..   -> shape (2, 2)
x[x > 3]     # boolean mask         -> [4., 5., 6.]
x[[1, 0]]    # rows by index list   -> rows swapped
x[None, :]   # add an axis in front -> shape (1, 2, 3)
```

Slices are **views**: they share memory with the original, so writing to a slice changes the original. Boolean and list indexing make copies.

### Vectorization

Arithmetic applies to every element at once, in compiled code:

```python
x * 2          # every element doubled
x + x          # element-wise sum
np.sqrt(x)     # element-wise square root
x @ x.T        # matrix multiplication, shape (2, 2)
```

Note `*` is element-wise and `@` is matrix multiplication. Confusing them is a classic bug.

A Python `for` loop over array elements is the thing to avoid. The demo below runs about 50 times faster vectorized than as a loop.

### axis

Reductions such as `sum`, `mean` and `max` take an `axis`: the axis that *disappears*.

```python
x.sum()          # 21.0            all elements
x.sum(axis=0)    # [5., 7., 9.]    rows collapse -> one value per column, shape (3,)
x.sum(axis=1)    # [6., 15.]       columns collapse -> one value per row, shape (2,)
x.sum(axis=1, keepdims=True)   # [[6.], [15.]]   shape (2, 1)
```

`keepdims=True` keeps the collapsed axis with length 1, which is what makes the result broadcast back against the original.

### Broadcasting

Broadcasting lets arrays of different shapes be combined without copying. The rule: line the shapes up from the **right**; two dimensions are compatible if they are equal or one of them is 1; a missing dimension counts as 1. A dimension of 1 is stretched to match.

| Shapes | Result | Example |
|---|---|---|
| `(2, 3)` and `()` | `(2, 3)` | Matrix times a number |
| `(2, 3)` and `(3,)` | `(2, 3)` | Subtract a per-column mean from every row |
| `(2, 3)` and `(2, 1)` | `(2, 3)` | Divide every row by its own norm |
| `(n, 1, d)` and `(1, m, d)` | `(n, m, d)` | Every pair of rows from two matrices |
| `(2, 3)` and `(2,)` | Error | 3 and 2 do not match |

The last row is why `keepdims=True` matters: per-row values must have shape `(2, 1)`, not `(2,)`, to divide a `(2, 3)` matrix row by row.

### Worked example

Two vectors, `a = [3, 4]` and `b = [4, 3]`:

- Norms: `|a| = sqrt(9 + 16) = 5`, `|b| = 5`.
- Dot product: `3·4 + 4·3 = 24`.
- Cosine similarity: `24 / (5 · 5) = 0.96`.

Normalize first and the division disappears: `a/5 = [0.6, 0.8]`, `b/5 = [0.8, 0.6]`, and their dot product is `0.48 + 0.48 = 0.96`. So for unit-length vectors, cosine similarity *is* the dot product, and a single matrix multiplication gives every pair at once.

## Build it from scratch

[numpy_basics.py](numpy_basics.py) builds a working vector search in about 30 lines of logic.

Normalize every row, using `keepdims` so the norms broadcast:

```python
def normalize_rows(x):                                   # x: (n, d)
    norms = np.linalg.norm(x, axis=1, keepdims=True)     # (n, 1)
    return x / np.where(norms == 0, 1.0, norms)          # (n, d)
```

All pairwise similarities in one matrix multiplication:

```python
def cosine_similarity_matrix(a, b):                      # (n, d), (m, d)
    return normalize_rows(a) @ normalize_rows(b).T       # (n, d) @ (d, m) -> (n, m)
```

The best `k` without sorting everything:

```python
candidates = np.argpartition(scores, -k)[-k:]            # the top k, in no particular order
return candidates[np.argsort(scores[candidates])[::-1]]  # sort just those k
```

And `softmax`, which turns a model's raw scores into probabilities. It subtracts the maximum first, which leaves the result unchanged but stops `exp` overflowing; the test with scores of 1000 fails without it.

Run the comparison:

```bash
uv run python tracks/01-python/lessons/08-numpy/numpy_basics.py
```

```
20,000 documents x 384 dimensions
pure Python loop: 1.07s (estimated)
NumPy:            0.0215s  (50x faster)
```

Those are the author's numbers; yours will differ, but the gap will not. This brute-force search, comparing the query with every document, is exact and is perfectly adequate up to roughly a hundred thousand vectors. Lesson 7.5 covers what to do beyond that.

## In production

- **PyTorch** tensors behave like NumPy arrays with GPU support and automatic differentiation. `axis` is called `dim` there; almost everything else is the same.
- Embedding APIs and vector databases exchange vectors as arrays of `float32`. Use `float32` for embeddings: half the memory of the default `float64`, with no meaningful loss.
- `np.einsum` and `np.linalg` cover most linear algebra. SciPy adds sparse matrices, which the BM25 libraries in lesson 7.2 use.
- Seed randomness with `np.random.default_rng(seed)` so experiments are reproducible.

## Pitfalls

- **Shape `(n,)` versus `(n, 1)` versus `(1, n)`.** They broadcast differently. Print shapes; use `keepdims=True`.
- **Silent broadcasting.** Subtracting a `(n,)` vector from a `(n, 1)` column gives an `(n, n)` matrix with no error. If a result's shape surprises you, stop.
- **`*` instead of `@`.** Element-wise product where you meant matrix multiplication.
- **Views.** `row = x[0]; row[0] = 99` changes `x`. Use `.copy()` when you need independence.
- **Integer arrays.** `np.array([1, 2, 3]) / 2` is fine, but assigning a float into an integer array truncates it silently.
- **Comparing floats with `==`.** Use `np.allclose` or `pytest.approx`.
- **Looping "just this once".** If you write `for i in range(len(x))` over an array, look for the vectorized form.

## Exercises

See [exercises.md](exercises.md). Solutions: [numpy_basics_solutions.py](numpy_basics_solutions.py).

## Quiz

1. `x` has shape `(5, 3)`. What is the shape of `x.mean(axis=0)`? Of `x.mean(axis=1, keepdims=True)`?
2. Can shapes `(4, 3)` and `(4,)` be broadcast together? What about `(4, 3)` and `(3,)`?
3. Why is cosine similarity a plain dot product for normalized vectors?
4. What is the difference between `a * b` and `a @ b`?
5. Why does `softmax` subtract the maximum before exponentiating?

<details>
<summary>Answers</summary>

1. `(3,)` and `(5, 1)`.
2. No: aligned from the right, 3 and 4 do not match. Yes: 3 matches 3.
3. Cosine is the dot product divided by both lengths; if both lengths are 1, the division does nothing.
4. Element-wise product versus matrix multiplication.
5. To avoid overflow in `exp` for large scores; the result is mathematically unchanged.

</details>

## Interview questions

1. **Why is NumPy faster than Python lists?** Contiguous typed memory, operations in compiled loops, no per-element Python objects or type checks, and use of vectorized CPU instructions.
2. **Explain broadcasting.** Shapes aligned from the right; dimensions equal or 1; size-1 dimensions stretched without copying. Give the per-row normalization example.
3. **Compute cosine similarity between one query and a million documents efficiently.** Pre-normalize the documents once, normalize the query, one matrix-vector product, `argpartition` for top-k; mention `float32`, and approximate search when exact becomes too slow.
4. **Implement softmax and explain the numerical issue.** Subtract the max, exponentiate, divide by the sum along the right axis.
5. **Dot product, cosine similarity or Euclidean distance for embeddings?** For normalized vectors all three give the same ranking. Cosine ignores length; use whichever the embedding model was trained with.
