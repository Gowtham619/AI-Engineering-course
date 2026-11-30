# Exercises: 7.5 Vector search

Solutions are in [vector_search_solutions.py](vector_search_solutions.py).

## 0. By hand

1. 20 million vectors of 1,024 dimensions. Memory as float32, int8, binary, and PQ with 32 one-byte codes?
2. An IVF index has 4,096 lists of roughly equal size over 20 million vectors. With `nprobe` 32, how many vectors does a query compare against?
3. Two 8-dimensional vectors have signs `+ + - + - - + +` and `+ - - + - + + +`. What is their Hamming distance as binary codes?

<details>
<summary>Answers</summary>

1. 81.9 GB, 20.5 GB, 2.6 GB, 0.64 GB.
2. `32 × 20,000,000 / 4,096`, about 156,000, under 1% of the collection.
3. 2 (positions 2 and 6 differ).

</details>

## 1. The cheapest setting

Write `cheapest_nprobe(index, queries, truth, target)`. Find the smallest `nprobe` reaching recall 0.8, 0.9, 0.95 and 0.99 on 100,000 vectors with 256 lists. How does the cost grow as the target rises?

<details>
<summary>Answer</summary>

8, 16, 32 and 64 probes (recall 0.886, 0.946, 0.982 and 0.993). Each extra "nine" of recall roughly doubles the probes, and so the work. The last few percent of recall are the most expensive.

</details>

## 2. Memory

Write `memory_gb(n, dim, representation)` and produce the table for 100 million 768-dimensional vectors. Which representations fit on one machine with 256 GB of memory, leaving room for everything else?

## 3. Shorter vectors

Write `truncation_quality(dims)`: keep the first `d` dimensions of the course model's vectors, renormalize, and measure nDCG@10. The model was not trained for truncation. How much is lost?

<details>
<summary>Answer</summary>

128 dimensions 0.722, 64 0.707, 32 0.674, 16 0.620. Halving loses little; beyond that the loss grows. Models trained with Matryoshka representation learning put the most important information in the first dimensions deliberately, and lose less.

</details>

## 4. Rescoring depth

For binary codes and PQ, vary the shortlist size (10, 20, 50, 100, 200) before rescoring and plot nDCG@10. Where does it stop improving? What does a larger shortlist cost?

## 5. A graph index

Bring lesson 2.10's NSW index into this lesson's part 2 and measure recall and time per query against IVF at matched recall. Then install `hnswlib` (with the user's agreement) and compare its speed with your Python version at the same recall.

## 6. Stretch: FAISS

With the user's agreement to the installation, build `IndexFlatIP`, `IndexIVFFlat` and `IndexIVFPQ` from `faiss-cpu` on the 400,000-vector set. Compare build time, query time and recall with this lesson's implementations, and explain the differences in speed.
