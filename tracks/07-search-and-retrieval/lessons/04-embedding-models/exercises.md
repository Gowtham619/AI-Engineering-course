# Exercises: 7.4 Embedding models

Solutions are in [embeddings_solutions.py](embeddings_solutions.py).

## 0. By hand

1. Two unit vectors in three dimensions: `q = (0.6, 0.8, 0)` and `d = (0.8, 0.6, 0)`. What is their cosine similarity? And with `d2 = (0, 0, 1)`?
2. A batch has 4 query-document pairs. The similarity row for query 1 is `[0.9, 0.5, 0.4, 0.1]` (its own document first). At temperature 1 and at 0.1, what probability does the softmax give the right document?
3. A collection has 10 million documents embedded in 768 dimensions as 32-bit floats. How much memory do the vectors take? At 8 bits per number?

<details>
<summary>Answers</summary>

1. `0.48 + 0.48 = 0.96`; with `d2`, 0.
2. Temperature 1: `e^0.9 / (e^0.9 + e^0.5 + e^0.4 + e^0.1) = 2.46 / 6.28 = 0.39`. Temperature 0.1: `e^9 / (e^9 + e^5 + e^4 + e^1) = 0.977`. Low temperature makes the same similarities decisive.
3. `10^7 × 768 × 4 bytes = 30.7 GB`; at 8 bits, 7.7 GB.

</details>

## 1. Dimensions

Write `dimension_sweep(bench, dims)`: train with each dimension and measure development nDCG@10. Where do the returns diminish? What would you weigh against the gain in production?

## 2. How much data?

Write `data_sweep(bench, fractions)`: train on a fraction of the pairs and measure paraphrase nDCG@10 on development. Extrapolate: would more pairs still help?

<details>
<summary>Answer</summary>

72 pairs give 0.337, 180 give 0.547, 360 give 0.646, 720 give 0.681. The curve is flattening but still rising; more pairs would help, with diminishing returns. This is the main lever for a fine-tuned embedding model, and the reason synthetic pairs (lesson 5.9) are popular.

</details>

## 3. Temperature

Write `temperature_sweep(bench, temperatures)`. Explain the shape of the curve.

<details>
<summary>Answer</summary>

0.01 gives 0.561, 0.05 gives 0.632, 0.2 gives 0.695, 1.0 gives 0.638. Very low temperature makes the loss chase the single hardest negative in each batch and overfit the training products; very high temperature makes all negatives look alike and the model learns weak distinctions. The best value depends on the data; tune it.

</details>

## 4. Unseen words

Write `nearest_titles(bench, encode, query, k)` and look at the nearest articles for a code query. Then change `Vocabulary.encode` so that unseen words all map to a single slot instead of 256 hashed slots. What happens to code queries, and why?

<details>
<summary>Answer</summary>

With one shared slot, every unseen word looks the same, so the code carries no information at all, and code queries fall to topic-only matching. Hashing into many slots means the same unseen string maps to the same slot in the query and the document, giving the model a weak exact-match signal.

</details>

## 5. Hard negatives from BM25

Instead of "another article about the same product", mine hard negatives from BM25: for each training query, take the highest-ranked BM25 document that is not relevant. Compare with the lesson's hard negatives.

## 6. Stretch: a pretrained model

With the user's agreement to the download (a few hundred megabytes), embed the benchmark with a small pretrained model from `sentence-transformers` and compare it with the lesson's bi-encoder. Which query type does each win, and why might a general-purpose model lose to a tiny model trained on this domain?
