# 7.8 Reranking

**Time:** about 4 hours. **Prerequisites:** 5.4, 7.4, 7.7. **Needs:** scikit-learn (in the dev group); `uv sync --group dl` for the cross-encoder.

**After this lesson you can:**

- Explain the two-stage design: cheap retrieval for recall, an expensive model for order
- Train a learning-to-rank reranker on query-document features
- Explain cross-encoders, late interaction (ColBERT) and LLM rerankers, and their costs
- Judge whether a reranker is worth its latency, from measurements

## Why it matters

First-stage retrieval has to be fast over the whole collection, so it compares precomputed representations: posting lists, document vectors. That speed limits how well it can judge relevance. A **reranker** looks only at the top 20 to 100 candidates and can afford a far more expensive model for each one: reading the query and document together, using many signals, even asking an LLM.

Reranking is often the single largest quality gain available in a RAG pipeline, and also the easiest place to waste latency on a model that does not help. This lesson measures both outcomes.

## Concept

### Two stages

```
query ─► first stage (BM25, embeddings, hybrid): whole collection, ~10 ms, top 50 ─► reranker: 50 candidates ─► top 10
```

The first stage is judged by **recall at its depth**: is the answer among the candidates at all? The reranker can only reorder; it cannot find what the first stage missed.

### Kinds of reranker

| Reranker | How it scores a candidate | Cost per query |
|---|---|---|
| **Learning to rank (LTR)** | A model (logistic regression, gradient-boosted trees such as LambdaMART) over features: retrieval scores, field matches, freshness, popularity | Very low |
| **Cross-encoder** | A transformer reads "query [SEP] document" as one sequence and outputs a score; every query word attends to every document word | One forward pass per candidate |
| **Late interaction (ColBERT)** | Precomputed vectors for every document *token*; score = sum over query tokens of the best match among document tokens ("MaxSim") | Larger index; cheap scoring |
| **LLM reranker** | A prompt shows the query and candidates and asks for an ordering (listwise) or a score per candidate (pointwise) | Slow and expensive; strong |

The cross-encoder is the usual default in RAG: much more accurate than a bi-encoder because it sees query and document together, at a cost that is affordable for 20 to 100 candidates. Its accuracy comes from pretraining on large amounts of text and fine-tuning on millions of labelled pairs.

### Training objectives

- **Pointwise**: predict each candidate's relevance on its own.
- **Pairwise**: for two candidates, predict which is more relevant.
- **Listwise**: a softmax over a query's candidates with the relevant one as the target, the same loss as lesson 7.4's contrastive training.

## Build it from scratch

[reranking.py](reranking.py) takes the top 50 from lesson 7.7's weighted hybrid retrieval and reorders them with four rerankers. All training uses queries about the training products; results are on the test products.

```bash
uv run --group dl python tracks/07-search-and-retrieval/lessons/08-reranking/reranking.py
```

**Features and logistic regression.** Eight signals per candidate: BM25, dense and fused scores, whether a model code in the query appears in the document, overlap between query and title, whether the query names the document's product, and the page type. Trained to predict "this is the answering article".

**Late interaction.** The course embedding model's vectors for every token, compared by MaxSim:

```python
(self.model.token_vectors(query) @ self.doc_tokens[doc_id].T).max(axis=1).sum()
```

**A cross-encoder.** A two-layer transformer over `[CLS] query [SEP] document`, trained listwise over each query's top 20 candidates.

**An LLM reranker.** A listwise prompt with defensive parsing: invalid numbers and duplicates are dropped, anything left out is appended in its original order, and a failed call falls back to the first-stage order. Tested offline with `MockLLM`.

### Results

```
reranking the top 50 for 720 test queries:
reranker                          nDCG@10  keyword  paraphrase   code  ms/query
first stage only (hybrid)           0.738    0.719       0.715  0.781      7.99
features + logistic regression      0.806    0.734       0.730  0.954      8.43
late interaction (MaxSim)           0.563    0.597       0.490  0.602     11.29
cross-encoder                       0.618    0.657       0.574  0.624     17.43
answer in the top 50 (the ceiling for any reranker): 1.000
```

The answer is in the top 50 for every query, so the first stage leaves rerankers nothing to find, only an order to fix.

- **The feature reranker gains 0.068**, nearly all of it on code queries (0.781 to 0.954), for under half a millisecond per query. Its weights show why: the strongest are "the query names this product" and "the exact code matches", the two signals that pick out the right product, which the first stage's fixed formula could not weight properly.
- **Late interaction makes results worse.** The course model was trained to produce good *pooled* vectors; its individual token vectors were never trained to be compared one by one. ColBERT models are trained with MaxSim as their objective. A scoring rule only works with a model trained for it.
- **The cross-encoder also makes results worse**, after considerable work to get it this far (below).

### How the cross-encoder got to 0.618

The first version scored **0.033**: worse than random within the top 50. It was ranking the right answers near the bottom. Inspecting its scores showed it had learned topic and device kind but not product: for "what warranty does the Pulse camera have" it preferred "Ridge camera: warranty". Most candidates that share the query's product name are wrong answers (the same product's other articles), so a model that has not learned to *combine* "same topic" and "same product" learns that a product match predicts a wrong answer.

Each fix, measured on development queries:

| Change | nDCG@10 |
|---|---|
| First version: 400 single-query steps | 0.04 |
| Longer training (1,500 steps of 8 queries): fits training queries, loss 0.29 | 0.085 |
| An **exact-match flag** on each token: does it occur on the other side? | 0.569 |
| Wider (128) and trained longer | 0.599 |
| **Word vectors initialized from the course embedding model** | 0.631 |
| The first stage it is meant to improve | 0.703 |

Two lessons from that table. Longer training made the model fit its training products and fail on new ones: a small transformer trained from scratch on 720 queries memorizes product names instead of learning to *check* them. The exact-match flag, a standard device in neural ranking models trained from scratch, gives it that ability directly. And starting from pretrained word vectors helped, because they already knew which words mean the same thing: transfer learning in miniature. Even so, it does not catch up. Blending its score with the first stage's score (solutions) made results worse at every weight. Production cross-encoders work because of pretraining on billions of words and fine-tuning on millions of pairs, which no lesson-sized dataset replaces.

### Depth

From the solutions, the feature reranker on development queries:

```
rerank depth -> nDCG@10, ms per query
     5  0.689  8.2
    10  0.773  8.3
    20  0.790  8.3
    50  0.777  8.5
   100  0.777  8.7
```

Reranking only 5 candidates leaves the reranker too little to choose from. Beyond 20, quality slightly falls: more candidates are more chances for a wrong document to be promoted. Depth is a parameter to tune, not "the more the safer".

## In production

- **Use a pretrained cross-encoder** (open models such as the BGE and mixedbread rerankers, or a provider's rerank API) before training your own. Fine-tune it on your own pairs if your domain is unusual.
- **Measure latency at the depth you deploy**: a cross-encoder on 100 candidates of 512 tokens is a large batch on every query. Rerank 20 to 50, batch the pairs, use a GPU or a distilled model.
- **LTR is underrated.** Business signals (freshness, popularity, permissions, product availability) belong in a feature model, often stacked on top of a neural reranker's score.
- **LLM rerankers** are strong and expensive; use them for low-volume, high-value queries, or to label data for training a cheaper reranker (lesson 5.9).
- **Check first-stage recall at the rerank depth.** If the answer is not in the candidates, no reranker helps.
- **Evaluate reranking per segment**: as this lesson shows, gains often concentrate in one kind of query.

## Pitfalls

- **Assuming a reranker always helps.** Two of four made results worse here.
- **A scoring rule the model was not trained for** (MaxSim on pooled-vector models).
- **Training a cross-encoder from scratch** on a small dataset.
- **Reranking too deep**: more latency and, sometimes, worse results.
- **Ignoring first-stage recall.**
- **Trusting LLM output format**: parse defensively and keep a fallback order.
- **Reading single coefficients of correlated features** as causes.

## Exercises

See [exercises.md](exercises.md). Solutions: [reranking_solutions.py](reranking_solutions.py).

## Quiz

1. Why have two stages instead of running the best model on everything?
2. What limits how much a reranker can improve results?
3. Why can a cross-encoder be more accurate than a bi-encoder?
4. Why did late interaction hurt here?
5. Why did the first cross-encoder rank the right answers low, and what fixed most of it?
6. Why did reranking 50 candidates score slightly worse than reranking 20?

<details>
<summary>Answers</summary>

1. The best models are too slow to run on every document; a fast first stage narrows the collection to a few candidates the expensive model can afford.
2. First-stage recall at the rerank depth: it can only reorder what it is given.
3. It reads query and document together, so every query word can attend to every document word; a bi-encoder compresses each into one vector separately.
4. The model's token vectors were never trained to be compared token by token; MaxSim needs a model trained with it.
5. It learned that product-name matches usually mark wrong answers (the product's other articles) without learning to combine them with topic matches; an explicit exact-match flag per token and pretrained word vectors fixed most of it.
6. More candidates give more chances for an imperfect reranker to promote a wrong document; depth must be tuned.

</details>

## Interview questions

1. **Design the retrieval stack for a RAG system.** Hybrid first stage tuned for recall at the rerank depth, a pretrained cross-encoder on the top 20 to 50, evaluation of recall and nDCG per segment, and a latency budget per stage.
2. **When is a reranker not worth it?** When first-stage ordering is already near the ceiling, when latency budgets are tight, or when the reranker is untrained for your domain; measure.
3. **Cross-encoder, ColBERT or LLM reranker?** Cross-encoder as the default; ColBERT when you want token-level matching with precomputation and can afford the larger index; LLM rerankers for low volume or for generating training labels.
4. **How would you train a reranker for your domain?** Start from a pretrained cross-encoder, mine hard negatives from your first stage, label pairs from clicks or with an LLM checked by people, fine-tune listwise, evaluate on held-out queries.
5. **What features would you give a learning-to-rank model?** Retrieval scores, field-level matches, exact identifier matches, freshness, popularity, quality signals and permissions.
6. **How do you pick the rerank depth?** Sweep it on judged development queries for quality and latency, and check first-stage recall at each depth.
