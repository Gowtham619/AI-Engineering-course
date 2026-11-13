# 3.1 Vectors and matrices

**Time:** about 3 hours. **Prerequisites:** 1.8.

**After this lesson you can:**

- Compute dot products, norms, cosine similarity and distances, and say what each means geometrically
- Multiply matrices and predict the shape of the result
- Read a matrix as a transformation of space
- Recognise the linear algebra inside an embedding lookup and a neural network layer

## Why it matters

Everything a model does is linear algebra with a few non-linear steps in between. An embedding is a vector. "These two texts are similar" means their vectors point in nearly the same direction. A neural network layer is a matrix multiplication plus a bias. Attention is dot products followed by a weighted sum. If you can read these operations as geometry, model architecture diagrams and papers stop looking like notation and start describing things you can picture.

You used these operations in lesson 1.8 as NumPy calls. This lesson is about what they mean.

## Concept

### Vectors

A vector is a list of numbers. Geometrically it is an arrow from the origin to a point, with a **direction** and a **length**. An embedding with 768 numbers is an arrow in 768-dimensional space; you cannot picture it, but every rule from two dimensions still holds.

**Length (norm).** For `a = [3, 4]`, the length is `sqrt(3² + 4²) = 5`.

**Dot product.** Multiply matching components and add: for `a = [3, 4]` and `b = [4, 3]`, `a · b = 3·4 + 4·3 = 24`.

The dot product has a geometric meaning:

```
a · b = |a| |b| cos(angle between them)
```

So it is large when the vectors are long *and* point the same way, zero when they are perpendicular, and negative when they point in opposing directions.

**Cosine similarity** divides out the lengths, leaving only the angle:

```
cos = a · b / (|a| |b|) = 24 / (5 · 5) = 0.96
```

| Cosine | Meaning |
|---|---|
| 1 | Same direction |
| 0 | Perpendicular: unrelated |
| −1 | Opposite directions |

This is the standard similarity measure for embeddings, because the direction of an embedding carries the meaning while its length often reflects irrelevant things such as text length.

**Euclidean distance** is the length of the difference, `|a − b|`. For vectors of length 1, cosine similarity and Euclidean distance always rank neighbours in the same order, which is why many systems normalize embeddings once and then use plain dot products.

**Projection.** The projection of `a` onto `b` is the part of `a` that lies along `b`: its shadow. What is left over is perpendicular to `b`. This is how a direction can be removed from a set of vectors (exercise 5).

### Matrices

A matrix is a grid of numbers with a shape: rows by columns. It can be read three ways, all useful:

1. **A table of data**: each row is an example, each column a feature. A batch of 32 embeddings of dimension 768 is a `32 × 768` matrix.
2. **A stack of vectors**: an embedding table has one row per token.
3. **A transformation**: multiplying a vector by a matrix moves it somewhere else.

### Matrix multiplication

Entry `(i, j)` of `A @ B` is the dot product of row `i` of `A` with column `j` of `B`.

```
[1 2]   [5 6]   [1·5 + 2·7   1·6 + 2·8]   [19 22]
[3 4] @ [7 8] = [3·5 + 4·7   3·6 + 4·8] = [43 50]
```

The **shape rule**: `(m, n) @ (n, p)` gives `(m, p)`. The inner numbers must match and they disappear.

```
(32, 768) @ (768, 3072)  ->  (32, 3072)
```

Read every line of model code this way. Shape errors are the most common bug in machine learning, and the rule finds them before the code runs.

Two properties to remember:

- **Order matters.** `A @ B` is generally not `B @ A`. Rotating then stretching differs from stretching then rotating.
- **Multiplication composes transformations.** Applying `B` and then `A` to a vector is the same as applying the single matrix `A @ B`. A stack of linear layers with nothing between them therefore collapses into one layer, which is why networks need non-linear activations (lesson 3.4).

### Matrices as transformations

A `2 × 2` matrix moves every point of the plane. A rotation matrix turns vectors without changing their lengths or the angles between them. A scaling matrix stretches along the axes. The transpose `Aᵀ` swaps rows and columns; for a rotation it is the inverse, turning everything back.

### The two operations a network is built from

**Embedding lookup.** An embedding table is a matrix of shape `(vocabulary size, dimension)`. Turning token ID 2 into a vector is selecting row 2.

**Linear layer.** `y = x W + b`. With `x` of shape `(batch, inputs)`, `W` of shape `(inputs, outputs)` and `b` of shape `(outputs,)`, the result is `(batch, outputs)`. Each output is a dot product of the input with one column of `W`, plus a bias. A dot product measures alignment, so each output unit answers "how much does this input look like the pattern stored in my weights?"

## Build it from scratch

[vectors_matrices.py](vectors_matrices.py), tested in [test_vectors_matrices.py](test_vectors_matrices.py).

`matmul` is the definition written as loops, so you can see there is nothing more to it:

```python
for i in range(a.shape[0]):
    for j in range(b.shape[1]):
        result[i, j] = dot(a[i, :], b[:, j])
```

The tests state the geometry as assertions. A rotation preserves lengths and angles. Rotating then stretching differs from stretching then rotating, but applying the two in sequence equals applying their product. For unit vectors, ranking by cosine and ranking by distance agree exactly.

`linear_layer` is one line, and the test works a small case by hand:

```python
x = [[1, 2, 3]]                         # one example, three inputs
W = [[1, 0], [0, 1], [1, 1]]            # three inputs -> two outputs
b = [10, 20]
x @ W + b                               # [[1+3+10, 2+3+20]] = [[14, 25]]
```

## In production

- Use `@` and NumPy or PyTorch, never hand-written loops. `np.linalg.norm`, `np.dot` and `np.einsum` cover everything here.
- Embedding APIs usually return unit-length vectors, in which case dot product and cosine similarity are the same number. Check the documentation; if not, normalize once at ingestion time.
- Parameter counts follow directly from shapes: a layer from `m` inputs to `n` outputs has `m × n + n` parameters. Exercise 4 computes this for a whole network.
- GPUs exist because matrix multiplication parallelizes well. Model speed is, to a first approximation, the speed of matrix multiplication.

## Pitfalls

- **Mixing up `*` and `@`.** Element-wise product versus matrix product (lesson 1.8).
- **Multiplying in the wrong order.** Check shapes: the inner dimensions must match.
- **Comparing embeddings from different models.** Their spaces are unrelated; the numbers are meaningless.
- **Dot product on unnormalized vectors when you meant cosine.** Longer vectors win regardless of direction.
- **Reading meaning into individual components.** Embedding dimensions have no fixed interpretation; only relationships between vectors do.
- **Row versus column convention.** This course and PyTorch write `x @ W` with examples as rows. Textbooks often write `W x` with column vectors. Both are right; check which one a source uses.

## Exercises

See [exercises.md](exercises.md). Solutions: [vectors_matrices_solutions.py](vectors_matrices_solutions.py).

## Quiz

1. What is the dot product of `[1, 2, 3]` and `[4, 5, 6]`?
2. Two vectors have cosine similarity 0. What does that mean geometrically?
3. What is the shape of `(8, 512) @ (512, 2048)`? Can you compute `(8, 512) @ (8, 512)`?
4. Why does cosine similarity ignore vector length, and why is that useful for embeddings?
5. Why would two linear layers with nothing between them be pointless?
6. How many parameters does a linear layer from 768 inputs to 3,072 outputs have?

<details>
<summary>Answers</summary>

1. 4 + 10 + 18 = 32.
2. They are perpendicular: neither points at all in the other's direction.
3. `(8, 2048)`. No: the inner dimensions, 512 and 8, do not match.
4. It divides by both lengths, leaving only the angle. Direction carries meaning; length often reflects things like text length.
5. Their combined effect is one matrix, the product of the two, so they can express nothing a single layer cannot.
6. 768 × 3,072 + 3,072 = 2,362,368.

</details>

## Interview questions

1. **Cosine similarity, dot product or Euclidean distance for embeddings?** For normalized vectors they give the same ranking. Cosine ignores magnitude; dot product rewards it; use what the embedding model was trained with.
2. **What does a matrix multiplication do in a neural network layer?** Each output is a weighted sum of the inputs, a dot product with a learned pattern; the matrix maps the input space to a new space.
3. **Why do neural networks need activation functions?** Compositions of linear maps are linear; non-linearities between layers let the network represent functions that are not.
4. **Walk through the shapes of a forward pass.** Token IDs `(batch, tokens)`, embedding lookup to `(batch, tokens, dim)`, each layer preserving or changing the last dimension, final projection to `(batch, tokens, vocabulary)`.
5. **What is an embedding, mathematically?** A row of a learned matrix; a point in a space where distance or angle reflects similarity of meaning.
