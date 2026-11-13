# 3.2 Linear transformations and decompositions

**Time:** about 3.5 hours. **Prerequisites:** 3.1.

**After this lesson you can:**

- Explain rank, eigenvectors and singular values in plain terms
- Use the SVD to build the best low-rank approximation of a matrix
- Implement PCA and interpret its output
- Explain why LoRA works and how many parameters it saves

## Why it matters

A matrix with millions of numbers often contains far less information than its size suggests. Decompositions reveal that hidden structure. Two applications make this essential for AI engineering:

- **LoRA**, the standard way to fine-tune large models cheaply (lesson 5.8), is a direct application of low-rank approximation. You cannot understand what its `rank` setting means without this lesson.
- **PCA** reduces high-dimensional data to a few dimensions, which is how embeddings are visualized, compressed and analysed.

## Concept

### Rank: how much a matrix really contains

The **rank** of a matrix is the number of independent directions in it. Consider:

```
[1  2  3]
[2  4  6]
[3  6  9]
```

Nine numbers, but every row is a multiple of `[1, 2, 3]`. Its rank is 1, and it can be stored as one column times one row: `[1, 2, 3]ᵀ × [1, 2, 3]`, six numbers. A rank-`r` matrix of shape `m × n` can always be written as an `m × r` matrix times an `r × n` matrix.

That factorization is the whole idea behind compression of matrices: if the rank is low, or nearly low, store the two thin factors.

### Eigenvectors

Most vectors change direction when multiplied by a matrix. An **eigenvector** is one that does not: it is only stretched or shrunk. The stretch factor is its **eigenvalue**.

```
A v = λ v
```

For `A = [[2, 0], [0, 0.5]]`, the vector `[1, 0]` is an eigenvector with eigenvalue 2 and `[0, 1]` one with eigenvalue 0.5. Eigenvectors are the natural axes of a transformation, the directions along which it acts as simple scaling.

Multiply any vector by `A` repeatedly and it swings toward the eigenvector with the largest eigenvalue, because that component grows fastest. That is **power iteration**, and it is how PageRank was computed.

### Singular value decomposition

Eigenvectors exist only for square matrices. The **SVD** works for any matrix and is the most useful decomposition in applied linear algebra:

```
A = U Σ Vᵀ
```

- `Vᵀ` rotates the input onto a set of perpendicular directions.
- `Σ` is diagonal: it scales each direction by a **singular value**, sorted largest first.
- `U` rotates the result into the output space.

Read it as: every matrix, however complicated, is a rotation, a scaling along perpendicular axes, and another rotation. The singular values say how much each direction matters.

### Low-rank approximation

Keep only the `k` largest singular values and their directions, and you get the **best possible rank-`k` approximation** of the matrix (the Eckart–Young theorem). The error is exactly the size of what you dropped: the square root of the sum of the squared discarded singular values.

If a `1000 × 1000` matrix has singular values that fall off quickly, the top 10 may capture nearly all of it. Storing them takes `10 × (1000 + 1000 + 1)` ≈ 20,000 numbers instead of 1,000,000: a 50-fold compression.

### PCA

Principal component analysis asks: along which directions does my data vary the most?

1. **Centre** the data by subtracting the mean of each column.
2. Take the **SVD** of the centred data.
3. The rows of `Vᵀ` are the **principal components**: perpendicular directions, ordered by how much variance the data has along each.
4. **Project** the data onto the first few to get a low-dimensional version.

The squared singular values, divided by `n − 1`, are the variances along each component. Their share of the total is the **explained variance ratio**: "the first two components keep 85% of the variation".

Picture a cloud of points shaped like a long, thin cigar lying diagonally. The first component points along the cigar. One coordinate along that direction nearly determines where each point is, so two numbers per point can be replaced by one with little loss.

### LoRA

A large model's weight matrix `W` might be `4096 × 4096`: 16.8 million parameters. Fine-tuning normally updates all of them. LoRA rests on an observation: the *change* a fine-tune needs to make to `W` has low rank. So freeze `W` and learn only a low-rank correction:

```
W' = W + B A        B: (4096, r)    A: (r, 4096)
```

With `r = 8`, `B` and `A` together have `8 × (4096 + 4096) = 65,536` parameters, 0.4% of the original. The `rank` you set when configuring LoRA is this `r`: the number of independent directions in which the adapter is allowed to change the layer.

## Build it from scratch

[decompositions.py](decompositions.py), tested in [test_decompositions.py](test_decompositions.py).

Power iteration, four lines:

```python
v = rng.normal(size=n)
for _ in range(steps):
    v = matrix @ v
    v /= np.linalg.norm(v)
```

Low-rank approximation keeps the first `k` columns of `U`, values of `S` and rows of `Vt`:

```python
u, s, vt = np.linalg.svd(matrix, full_matrices=False)
return (u[:, :k] * s[:k]) @ vt[:k]
```

The test confirms the Eckart–Young theorem numerically: for each `k`, the reconstruction error equals the square root of the sum of the squared dropped singular values.

`PCA` is the four steps above:

```python
self.mean_ = x.mean(axis=0)
centred = x - self.mean_
_, s, vt = np.linalg.svd(centred, full_matrices=False)
self.components_ = vt[:self.n_components]
variance = s ** 2 / (len(x) - 1)
```

The test builds exactly the diagonal cigar: 500 points spread widely along `y = x` and narrowly across it. PCA recovers the diagonal as the first component, reports that it explains over 98% of the variance, and reconstructs every point from a single number with under 15% error.

`lora_update` adds `b @ a` to a weight matrix, and the test checks that the change has exactly rank 4 while using an eighth of the parameters.

## In production

- `sklearn.decomposition.PCA` for PCA; `TruncatedSVD` for sparse data. Project P04 checks your implementation against scikit-learn's.
- For visualizing embeddings in two dimensions, PCA is fast and linear; UMAP and t-SNE preserve local neighbourhoods better but distort global distances. Never read distances between far-apart clusters in those plots as meaningful.
- The `peft` library implements LoRA for transformers (lesson 5.8). Typical ranks are 4 to 64.
- Some embedding models are trained so the first `k` dimensions of a vector are a usable shorter embedding, a learned alternative to applying PCA afterwards.
- Product quantization (lesson 2.10) and weight quantization (lesson 12.3) are other ways to compress; they reduce precision rather than rank.

## Pitfalls

- **Forgetting to centre before PCA.** The first component then points at the mean of the data instead of along its variation.
- **Not scaling features.** A column measured in thousands dominates one measured in fractions. Standardize when columns have different units.
- **Treating principal components as meaningful concepts.** They are directions of variance, which may or may not correspond to anything interpretable.
- **Sign ambiguity.** A component and its negative are equally valid. Two libraries can return opposite signs; compare up to sign.
- **Choosing the number of components by habit.** Look at the explained variance.
- **Assuming a higher LoRA rank is always better.** It adds parameters and the risk of overfitting; many tasks do well at rank 8 or 16.

## Exercises

See [exercises.md](exercises.md). Solutions: [decompositions_solutions.py](decompositions_solutions.py).

## Quiz

1. What is the rank of a matrix in which every row is a multiple of the first?
2. What is special about an eigenvector?
3. In `A = U Σ Vᵀ`, what do the singular values tell you?
4. Why must data be centred before PCA?
5. A `2048 × 2048` layer is adapted with LoRA at rank 16. How many trainable parameters, and what fraction of the original?
6. What does an explained variance ratio of `[0.7, 0.2, 0.05, ...]` say about the data?

<details>
<summary>Answers</summary>

1. 1.
2. Multiplying it by the matrix only scales it; its direction does not change.
3. How strongly the matrix acts along each of its principal directions, in decreasing order.
4. PCA measures variation around the mean. Uncentred, the dominant direction is just the offset from the origin.
5. 16 × (2048 + 2048) = 65,536, which is about 1.6% of 4,194,304.
6. Two directions hold 90% of the variation, so the data is close to two-dimensional.

</details>

## Interview questions

1. **Explain PCA.** Centre, find perpendicular directions of maximum variance via SVD or the covariance matrix's eigenvectors, project onto the top few; mention explained variance and the linearity assumption.
2. **What is the SVD and why is it useful?** Any matrix as rotation, scaling, rotation; gives the best low-rank approximation; underlies PCA, compression, recommender systems and LoRA's rationale.
3. **How does LoRA reduce the cost of fine-tuning?** Freeze the weights, train a rank-`r` update `BA` per layer; parameters fall from `m × n` to `r(m + n)`; adapters are small files and can be merged into the weights for inference.
4. **When would dimensionality reduction hurt?** When the discarded directions carry the signal you need, such as rare but important features, or when the structure is strongly non-linear.
5. **You have 1,536-dimensional embeddings and a memory problem. What are your options?** A shorter embedding from a model that supports truncation, PCA to fewer dimensions, quantization to fewer bits; measure retrieval recall after each.
