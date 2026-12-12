# Exercises: 7.8 Reranking

Solutions are in [reranking_solutions.py](reranking_solutions.py).

## 0. By hand

1. A cross-encoder takes 4 ms per candidate on a GPU in batches. What does reranking 50 candidates cost per query, and how many queries a second can one GPU serve?
2. The first stage has answer recall of 0.85 at depth 20 and 0.97 at depth 100. A perfect reranker is applied at each depth. What is the best possible answer recall@10 in each case?
3. A query has 3 candidates. A pointwise model scores them 0.2, 0.9, 0.5; a listwise softmax over the same scores gives what probabilities?

<details>
<summary>Answers</summary>

1. If the 50 pairs run as one batch, roughly the time of one batch, often 10 to 30 ms; if strictly sequential, 200 ms. Batching decides throughput: at 20 ms per batch, about 50 queries a second.
2. 0.85 and 0.97: a reranker cannot exceed first-stage recall at its depth.
3. `softmax(0.2, 0.9, 0.5) = (0.23, 0.46, 0.31)`.

</details>

## 1. What the reranker learned

Write `feature_weights(reranker)`. Which features matter most? Remove the two strongest and retrain: how much of the gain is left?

<details>
<summary>Answer</summary>

"Product named" (+2.39), dense score (+2.33) and exact code match (+1.76) lead. Several features are correlated (the fused score contains the dense and BM25 scores), so single weights should not be read as causes; ablation, retraining without a feature, measures what it contributes.

</details>

## 2. Depth

Write `depth_sweep(bench, stage, reranker, queries, depths)`. Which depth would you deploy, and what would change your choice?

## 3. A better cross-encoder input

Add the first-stage fused score as an extra input to the cross-encoder (for example, as a learned scalar added to its output). Does the result beat the first stage now?

## 4. An LLM reranker, offline

Write a scripted `MockLLM` that returns the answer's position first for half the queries and a random order for the rest. Run `llm_rerank` with it on the top 20 and measure nDCG@10. What does the result say about how good an LLM reranker must be to help?

## 5. Business signals

Add a "popularity" feature to every document (random but fixed) and make the qrels prefer popular documents among ties. Retrain the feature reranker. How does a feature model absorb signals that no text model can see?

## 6. Stretch: a pretrained cross-encoder

With the user's agreement to the download, rerank the top 50 with a small pretrained cross-encoder from `sentence-transformers`. Compare with the feature reranker per query type, and measure its latency on your machine.
