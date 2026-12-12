# Exercises: 7.7 Hybrid search

Solutions are in [hybrid_solutions.py](hybrid_solutions.py).

## 0. By hand

BM25 returns `[A, B, C]` and embeddings return `[C, A, D]`.

1. Compute the RRF score of each document with `k = 60`, and the fused order.
2. BM25's scores are `[12, 6, 3]` and the embedding scores `[0.9, 0.8, 0.5]`. With min-max normalization and `alpha = 0.5`, compute each document's fused score (a document missing from a list gets that list's minimum, 0) and the order.
3. Why do the two methods disagree?

<details>
<summary>Answers</summary>

1. A: `1/61 + 1/62 = 0.0325`; C: `1/63 + 1/61 = 0.0323`; B: `1/62 = 0.0161`; D: `1/63 = 0.0159`. Order A, C, B, D.
2. BM25 normalized: A 1, B 0.333, C 0. Embeddings: C 1, A 0.75, D 0. Fused: A `0.5 × 0.75 + 0.5 × 1 = 0.875`; C 0.5; B 0.167; D 0. Order A, C, B, D.
3. Here they agree on the order; they would disagree when one retriever's top score is far above its second (the gap carries information) while ranks treat every step as equal. Change BM25's scores to `[12, 11.9, 3]` and recompute: B rises in score fusion, not in RRF.

</details>

## 1. A weaker embedding model

Write `Truncated(model, d)`, the course model cut to `d` dimensions. Rerun the comparison with `d = 16`. Does RRF help now? Explain using the per-type columns.

<details>
<summary>Answer</summary>

No: 0.557 against 0.620 for embeddings alone. BM25 is still badly wrong on paraphrase queries, and RRF still gives it an equal vote. Weighted fusion gains more than with the strong model (0.651, +0.031), because the weak model leaves more room on code queries.

</details>

## 2. Route by query

Write `routed(keyword, dense, queries, alpha_code, alpha_other)` and tune both alphas on development queries. What did the tuning learn?

## 3. RRF's k

Vary `k` in RRF (1, 10, 60, 200) with equal weights. How does `k` change the influence of top ranks? Does any `k` rescue equal-weight RRF here?

## 4. Depth

Fuse only the top 10 of each list instead of the top 100. Measure recall@10 and nDCG@10. When does list depth matter?

## 5. Significance by segment

Run the randomization test for weighted fusion against embeddings alone separately on keyword, paraphrase and code queries. On which segments is the difference real?

## 6. Stretch: fusion in a real engine

With the user's agreement to the installation, run OpenSearch's hybrid query (a search pipeline with a normalization processor) on the benchmark, with BM25 and a vector field from the course embedder. Compare its default combination with this lesson's tuned weighted fusion.
