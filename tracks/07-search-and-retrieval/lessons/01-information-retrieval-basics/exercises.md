# Exercises: 7.1 Information retrieval basics

Solutions are in [ir_basics_solutions.py](ir_basics_solutions.py).

## 0. By hand

A query has three relevant documents: A (grade 2), B (grade 1), C (grade 1). A system returns: X, A, Y, B, Z.

1. Precision@5, recall@5 and MRR@5 (counting any grade above 0 as relevant).
2. nDCG@5 (to three decimals).
3. What is the best nDCG@5 any ranking could reach, and what single change to this ranking raises nDCG the most?

<details>
<summary>Answers</summary>

1. Precision@5 = 2/5 = 0.4. Recall@5 = 2/3. MRR@5 = 1/2.
2. DCG = 3/log2(3) + 1/log2(5) = 1.893 + 0.431 = 2.323. Ideal = 3 + 1/log2(3) + 1/log2(4) = 3 + 0.631 + 0.5 = 4.131. nDCG = 0.562.
3. 1.0, with A, B, C in the first three places. Moving A from rank 2 to rank 1 adds the most: the gain of 3 moves from a discount of 0.63 to 1.

</details>

## 1. Linear gain

Write `ndcg_linear`, using the grade itself as the gain. Compute both versions for the lesson's systems. When would you prefer linear gain?

<details>
<summary>Answer</summary>

BM25 scores 0.389 with linear gain against 0.420 with exponential; the synonym system 0.457 against 0.485. Linear gain says a full answer is worth twice a partial one rather than three times. Prefer it when partially relevant documents are genuinely useful, as for RAG context, where a related page can still help.

</details>

## 2. Intervals

Write `bootstrap_interval(values)` for the mean of per-query scores. Report BM25 and the synonym system with intervals. Do the intervals overlap? Why is the paired randomization test still the better comparison?

<details>
<summary>Answer</summary>

[0.398, 0.442] and [0.464, 0.506] do not overlap. When intervals do overlap, the systems can still differ significantly: the per-query scores are strongly correlated (both find the easy queries easy), and a paired test removes that shared variation.

</details>

## 3. Pool depth

Write `pooling_bias(full, pool_from, other, depths)`, reporting the measured gap between two systems under pools of increasing depth, alongside the true gap. Then pool from *both* systems. Which fixes more: depth or diversity?

## 4. Metric agreement

Write `kendall_tau` and `metric_agreement`, ranking nine BM25 settings by each metric. Which metric disagrees most with nDCG@10, and why?

## 5. A judged-fraction warning

Add a `judged@10` column to the lesson's system table: the share of each system's top 10 that appears in the qrels. Which system would you distrust most on a collection with incomplete judgements?

## 6. Stretch: a public benchmark

With the user's agreement to the download (a few megabytes), load the BEIR SciFact collection, index it with `aicourse.bm25`, and compute nDCG@10 with `aicourse.ireval`. Compare with the published BM25 figure for SciFact. What could explain a difference?
