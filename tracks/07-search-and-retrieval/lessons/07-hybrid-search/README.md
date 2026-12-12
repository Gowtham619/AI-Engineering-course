# 7.7 Hybrid search

**Time:** about 3 hours. **Prerequisites:** 7.3, 7.4. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Combine keyword and embedding retrieval with reciprocal rank fusion and with weighted score fusion
- Normalize scores from retrievers that live on different scales
- Tune fusion on development data and confirm it on test data
- Recognise when fusion helps and when it hurts

## Why it matters

BM25 and embeddings fail in different places. Lesson 7.1 showed BM25 at 0.113 nDCG@10 on paraphrased queries; lesson 7.4 showed embeddings unable to recognise a model code they had never seen. A system that uses both should cover each one's blind spots, and **hybrid search** is the standard default in RAG systems for that reason.

"Use both" hides a real decision: how to combine two ranked lists into one. The popular answer, reciprocal rank fusion, needs no tuning and is widely recommended. This lesson measures it carefully, and finds the conditions under which it makes results worse.

## Concept

### Reciprocal rank fusion (RRF)

Score each document by its rank in each list:

```
RRF(d) = sum over retrievers of 1 / (k + rank of d)
```

with `k` usually 60. A document ranked first by one retriever and tenth by the other scores `1/61 + 1/70`. RRF uses only ranks, so it needs no calibration between retrievers whose scores are on different scales, and it has no parameter to tune if you accept `k = 60` and equal weights. That convenience is its appeal.

What it throws away: *how much* better one document is than the next. A BM25 score that is far above every other score (an exact match on a rare model code) becomes just "rank 1", the same as a narrow win.

### Weighted score fusion

Combine the scores themselves:

```
score(d) = alpha × dense(d) + (1 - alpha) × keyword(d)
```

The two scores must first be put on a common scale. BM25 scores here are around 13 for a top hit; cosine similarities around 0.93. Unnormalized, BM25 swamps the sum. Common choices:

- **Min-max**: map each list's scores to 0..1 within that query's results.
- **Z-score**: subtract the list's mean and divide by its standard deviation.

`alpha` is a parameter, and must be tuned on development queries.

### Other choices

- **Weighted RRF**: a weight per retriever, `w / (k + rank)`.
- **Routing**: choose weights per query, for example lean on BM25 when the query contains an identifier.
- **Retrieve from both, then rerank** (lesson 7.8): use fusion only to build a good candidate list, and let a stronger model order it.

## Build it from scratch

[hybrid.py](hybrid.py) retrieves the top 100 from BM25 (`aicourse.bm25`) and from the course embedding model, and fuses them. RRF is a few lines:

```python
for weight, results in zip(weights, result_lists):
    for rank, (doc, _) in enumerate(results[qid], start=1):
        scores[doc] = scores.get(doc, 0.0) + weight / (k + rank)
```

Weighted fusion normalizes each list per query, and gives a document missing from one list that list's lowest normalized score.

```bash
uv run python tracks/07-search-and-retrieval/lessons/07-hybrid-search/hybrid.py
```

### Tuning on development queries

```
min-max  normalization: best alpha on dev 0.9 (dev nDCG@10 0.733)
z-score  normalization: best alpha on dev 0.9 (dev nDCG@10 0.735)
none     normalization: best alpha on dev 1.0 (dev nDCG@10 0.717)
weighted RRF: best BM25 weight on dev 0.05 (dev nDCG@10 0.712)
```

Without normalization, the best "blend" is to ignore BM25 entirely (alpha 1.0): its large scores would otherwise dominate.

### Results on test queries

```
system                                all  keyword  paraphrase   code
BM25                                0.420    0.707       0.113  0.441
embeddings                          0.722    0.729       0.729  0.710
RRF (k = 60)                        0.576    0.733       0.384  0.613
RRF, BM25 weight 0.05               0.719    0.728       0.688  0.740
weighted, min-max, alpha 0.9        0.738    0.725       0.719  0.771
weighted, z-score, alpha 0.9        0.740    0.724       0.721  0.774
weighted, none, alpha 1.0           0.722    0.729       0.729  0.710

weighted, z-score, alpha 0.9 vs embeddings alone: +0.017, p = 0.0002
RRF, BM25 weight 0.05 vs embeddings alone: -0.004, p = 0.2000
RRF (k = 60) vs embeddings alone: -0.146, p = 0.0002
```

- **Standard RRF makes results much worse**: 0.722 to 0.576. It gives BM25 an equal vote, and BM25 is badly wrong on the third of queries that are paraphrases, so its wrong documents are pulled into every top 10: paraphrase queries fall from 0.729 to 0.384. It does not even help on code queries, where BM25 has something to offer: they fall too, from 0.710 to 0.613, because a rank cannot say how decisive BM25's exact match was. RRF is safe when both retrievers are reasonable on most queries; it is not safe when one is badly wrong on a large share.
- **Tuned weighted RRF** turns BM25's weight down to almost nothing and merely ties embeddings alone.
- **Weighted score fusion** is the only method that significantly beats embeddings alone: +0.017, almost entirely from code queries (0.710 to 0.774). The score carries information the rank does not: BM25's score on a code query is exceptionally high exactly when the code matches, and normalized score fusion lets that through.
- **Min-max and z-score** perform about the same here.

### Two more experiments

From the solutions. First, a weaker embedding model (the course model cut to 16 dimensions, 0.620), to test the common claim that RRF helps when the retrievers are comparable:

```
  BM25                           all 0.420  paraphrase 0.113  code 0.441
  embeddings                     all 0.620  paraphrase 0.707  code 0.447
  RRF (k = 60)                   all 0.557  paraphrase 0.399  code 0.553
  weighted, z-score, alpha 0.8   all 0.651  paraphrase 0.673  code 0.573
```

RRF still hurts, for the same reason: BM25 fails on paraphrases whatever the embedding model is. Weighted fusion gains more here (+0.031) than with the strong model, because the weak model leaves more for BM25 to add.

Second, routing: one alpha for queries containing a model code, another for the rest, both tuned on development queries:

```
routing by query (alpha 0.9 with a code, 1.0 without), full model: all 0.744  keyword 0.729  paraphrase 0.729  code 0.774
```

The tuning chose embeddings only for ordinary queries and a blend only where BM25 has something to offer. The best result in the lesson, from knowing *when* each retriever is useful.

### The general lesson

Fusion is not free. It helps when the second retriever adds information where the first is weak, and hurts when it adds noise where the first is strong. Look at where each retriever wins (by query type), measure the fusion against the better single retriever, and report the sign of the difference along with its significance.

## In production

- **Most databases offer hybrid search** with RRF as the default: Elasticsearch and OpenSearch, Weaviate, Qdrant, Vespa, pgvector setups via SQL. Check whether yours supports weights or score fusion, and measure before accepting the default.
- **Retrieve generously, then rerank.** A common pattern: union the top 50 to 100 of each retriever, then order the candidates with a cross-encoder (lesson 7.8). Fusion then only has to put the right documents in the candidate set, which is much easier than ordering them.
- **Keep keyword search for identifiers**, codes, names and exact phrases even when embeddings are strong.
- **Tune on development queries**, per collection: the right weights depend on your queries and your models.
- **Report by query segment.** A fused system that is better on average can be worse for an important segment.

## Pitfalls

- **Assuming RRF always helps.**
- **Adding raw scores** from different retrievers.
- **Tuning alpha on the test set.**
- **Reporting "significant" without the direction** of the difference.
- **Fusing shallow lists**: a document outside both top-k lists can never be found, however it is fused.
- **Ignoring query types** where one retriever is much worse.

## Exercises

See [exercises.md](exercises.md). Solutions: [hybrid_solutions.py](hybrid_solutions.py).

## Quiz

1. What does RRF compute, and why does it need no score calibration?
2. Why did RRF make results worse here?
3. Why must scores be normalized before a weighted sum?
4. Where did weighted fusion gain, and why there?
5. What did routing by query learn?
6. When is RRF a reasonable default?

<details>
<summary>Answers</summary>

1. The sum over retrievers of `1 / (k + rank)`; it uses only ranks, which are comparable across retrievers.
2. BM25 is badly wrong on paraphrase queries, and RRF gives its wrong results the same weight as the embedding model's right ones.
3. Retrievers' scores have different scales; without normalization the larger scale dominates.
4. On code queries: BM25's score is exceptionally high when the exact code matches, and score fusion passes that strength through.
5. To use embeddings alone for ordinary queries and to blend in BM25 only when the query contains a code.
6. When both retrievers are reasonably good on most queries, and when you lack judged data to tune weights; measure it anyway.

</details>

## Interview questions

1. **How would you combine keyword and vector search?** Retrieve from both, fuse with normalized weighted scores or RRF tuned on development queries, or rerank the union with a cross-encoder; evaluate per query segment against the best single retriever.
2. **RRF or weighted fusion?** RRF needs no calibration and is robust when both retrievers are decent; weighted score fusion can exploit score magnitudes and handle unequal retrievers, but needs normalization and tuning.
3. **Your hybrid system is worse than vector search alone. What do you check?** The keyword retriever's quality per segment, fusion weights, normalization, list depth, and whether a segment where keyword search is poor dominates the queries.
4. **How do you choose fusion weights?** Grid search on a judged development set, check stability, confirm on a held-out test set, and consider per-segment weights.
5. **Why keep keyword search if embeddings are good?** Identifiers, rare terms, exact phrases and explainability; and it is cheap.
6. **What depth of each list should you fuse?** Deep enough that relevant documents from either retriever are present, typically 50 to 100, especially before reranking.
