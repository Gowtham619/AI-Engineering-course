# Exercises: 3.2 Linear transformations and decompositions

Solutions are in [decompositions_solutions.py](decompositions_solutions.py).

## 1. How many components?

Write `components_for_variance(x, threshold)` returning the smallest number of principal components whose explained variance ratios add up to at least `threshold`. Test it on data with three independent directions of variance 100, 9 and 1: how many components for 90%? For 95%?

## 2. LoRA arithmetic

Write `lora_parameters(rows, cols, rank)` returning the full parameter count, the LoRA parameter count, and their ratio. Then fill in this table for a `4096 × 4096` layer:

| Rank | LoRA parameters | Fraction of full |
|---|---|---|
| 4 | | |
| 8 | | |
| 64 | | |
| 2048 | | |

What happens at rank 2048, and what does it tell you?

<details>
<summary>Answer</summary>

Rank 4: 32,768 (0.2%). Rank 8: 65,536 (0.4%). Rank 64: 524,288 (3.1%). Rank 2048: 16,777,216, exactly the full count. At half the matrix dimension the two factors hold as many numbers as the matrix itself, so the saving comes entirely from the rank being small.

</details>

## 3. Compression ratio

A rank-`k` SVD of an `m × n` matrix stores `k` columns of `U`, `k` singular values and `k` rows of `Vᵀ`. Write `compression_ratio(shape, k)` returning the stored numbers divided by `m × n`. Above what `k` does "compression" make a `100 × 100` matrix bigger?

## 4. Effective rank

Real matrices are rarely exactly low-rank; noise makes them technically full-rank. Write `effective_rank(matrix, tolerance)` counting the singular values that are at least `tolerance` times the largest. Build a `50 × 40` matrix of true rank 3, add tiny noise, and compare `np.linalg.matrix_rank` with your function.

## 5. See the spectrum

Generate three `200 × 200` matrices: random noise, a rank-5 matrix plus small noise, and a smooth image-like matrix such as `np.outer(np.sin(t), np.cos(t)) + t[:, None] * t[None, :]`. Plot their singular values on a log scale. Which could be compressed well, and how can you tell from the plot?

<details>
<summary>Answer</summary>

Noise has a flat, slowly declining spectrum: every direction matters about equally, so it cannot be compressed. The other two drop off a cliff after a few values, meaning a few directions carry almost everything. A sharp drop in the spectrum is the signature of a compressible matrix.

</details>

## 6. Stretch: PCA on embeddings

Take the clustered vectors from lesson 2.10's `make_clustered_data`, reduce them to 2 dimensions with your `PCA`, and plot them coloured by cluster. Then measure how nearest-neighbour recall changes when you search in 8 dimensions instead of 32. How much of the structure survives?
