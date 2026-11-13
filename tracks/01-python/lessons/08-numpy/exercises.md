# Exercises: 1.8 NumPy

Solutions are in [numpy_basics_solutions.py](numpy_basics_solutions.py). No Python loops over array elements are allowed in any answer.

## 0. Predict the shapes

Before running anything, write down the shape of each result, or "error". Then check.

```python
a = np.ones((4, 3))
b = np.ones(3)
c = np.ones((4, 1))
d = np.ones(4)

a + b
a * c
a + d
a @ b
a.T @ a
c + d
a[:, None, :] - a[None, :, :]
```

<details>
<summary>Answers</summary>

`(4, 3)`; `(4, 3)`; error (3 and 4 do not match); `(4,)`; `(3, 3)`; `(4, 4)`, the silent-broadcasting trap from the pitfalls; `(4, 4, 3)`.

</details>

## 1. Pairwise distances

Write `pairwise_distances(a, b)` returning the Euclidean distance between every row of `a` (shape `(n, d)`) and every row of `b` (shape `(m, d)`), as an `(n, m)` array. Use broadcasting: the last line of exercise 0 is the hint.

How much memory does the intermediate `(n, m, d)` array need for `n = m = 10,000` and `d = 384` in `float64`? What does that tell you about this approach?

<details>
<summary>Answer</summary>

10,000 × 10,000 × 384 × 8 bytes is about 307 GB. Broadcasting is elegant and can be hopelessly memory-hungry. The practical form uses the identity `|a − b|² = |a|² + |b|² − 2 a·b`, which needs only the `(n, m)` matrix product.

</details>

## 2. One-hot encoding

Write `one_hot(labels, num_classes)`: labels `[2, 0]` with 3 classes become `[[0, 0, 1], [1, 0, 0]]`. Hint: index with two arrays at once, `result[rows, columns] = 1`.

## 3. Standardize columns

Write `standardize(x)` so every column has mean 0 and standard deviation 1. Handle a constant column without dividing by zero.

## 4. Mean pooling with a mask

A text embedding model produces one vector per token, shape `(batch, tokens, d)`. Sequences are padded to the same length, and a mask of shape `(batch, tokens)` has 1 for real tokens and 0 for padding. Write `mean_pool(token_embeddings, mask)` that averages only the real tokens, returning `(batch, d)`. This is how most sentence-embedding models produce their output (lesson 7.4).

## 5. Stretch: batch search

Extend `search` to take a matrix of queries, shape `(q, d)`, and return the top `k` document indices for each as a `(q, k)` array, using `np.argpartition` with an `axis` argument and `np.take_along_axis`.
