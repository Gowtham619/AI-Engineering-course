# P11 Hybrid search with reranking

**Track:** 7. **Time:** 12-16 hours. **Prerequisites:** P10, lessons 7.4, 7.7, 7.8. **Needs:** scikit-learn (dev group); PyTorch only for the optional cross-encoder.

## What you build

A three-stage retrieval pipeline, the retrieval half of a production RAG system, and the evidence that each stage earns its place:

```
query ─► BM25 (code-aware) ─┐
                            ├─► fusion (tuned on dev) ─► top 20 ─► reranker ─► top 10
query ─► embeddings ────────┘
```

```
$ python p11_pipeline.py
tuned on dev: alpha 0.8, RRF BM25 weight 0.05; reranker trained in 4.1 s
pipeline                            all  keyword  paraphrase   code  ms/query
BM25 (code-aware)                 0.434    0.707       0.111  0.483      0.63
embeddings                        0.722    0.729       0.729  0.710      0.67
weighted fusion, alpha 0.8        0.758    0.721       0.707  0.846      1.13
weighted fusion + reranker        0.837    0.775       0.768  0.969      1.42
final pipeline vs embeddings: +0.115, p = 0.0002
```

The headline requirement is in the last line: **show, with numbers and a significance test, that the full pipeline beats either retriever alone**, on products that were used neither for training nor for tuning.

## The data

`aicourse.searchdata`'s benchmark: 810 help-centre documents, 1,800 queries in three types (keyword, paraphrase, code), products split into train, dev and test. The embedding model is `aicourse.embedder.CourseEmbedder` (lesson 7.4's bi-encoder).

## Requirements

### Retrieval

1. BM25 with an analyzer that keeps model codes as whole terms, and dense retrieval with the course embedding model. Retrieve the top 100 from each.

### Fusion

2. **Both** reciprocal rank fusion and weighted score fusion (with score normalization).
3. Tune RRF's per-retriever weight and the fusion `alpha` on **development** queries only.
4. Report equal-weight RRF as well, and explain its result.

### Reranking

5. A reranker over the top fused candidates, trained on **training** queries only. The reference uses learning to rank: logistic regression over features such as retrieval scores, exact code matches and whether the query names the document's product.
6. Optionally, a cross-encoder (lesson 7.8), measured against the feature reranker. Report it honestly whatever it scores.

### Evaluation

7. nDCG@10 on test queries for every stage, overall and by query type.
8. Milliseconds per query for every configuration, measured from scratch (no cached retrieval).
9. A paired randomization test of the final pipeline against each single retriever and against fusion without reranking, with the sign of each difference.

### Tests

10. Offline: the analyzer, every fusion method, that tuning uses development data, that reranking touches only the head of the list, and that the final pipeline significantly beats each single retriever.

## Getting started

Copy [starter/p11_pipeline_starter.py](starter/p11_pipeline_starter.py) into your repository as `p11_pipeline.py`. Reuse your P10 engine for BM25 if you like.

Suggested order:

1. Both retrievers and their nDCG by query type. Know where each wins before fusing.
2. Equal-weight RRF. Measure it against the better retriever. Expect a surprise, and explain it with the per-type columns.
3. Weighted fusion with normalization; tune `alpha` on development queries.
4. The feature reranker. Start with two features, add one at a time, and keep only those that help on development queries.
5. Depth: try reranking the top 10, 20 and 50.
6. The full report with latencies and significance tests.

Questions to answer in your README:

- Why does equal-weight RRF fall below embeddings alone here, and under what conditions would it help?
- Which reranker features carry the gain? Show an ablation.
- Where does the final pipeline gain most, by query type, and why?
- What does each stage cost in latency, and which would you drop first under a tight budget?
- If you tried a cross-encoder, how did it compare, and what would it need to win?

## Done when

- The final pipeline beats both single retrievers on test queries, with p < 0.01, and you report the sizes.
- Every setting was chosen on development or training data, never on test data.
- Latency is reported per stage.
- Tests pass offline.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Retrieval | Both retrievers, per-type results | Analyzer choices ablated |
| Fusion | RRF and weighted, tuned on dev | Query routing (lesson 7.7) tuned and compared |
| Reranker | Learned, trained on train products | Feature ablation; cross-encoder comparison |
| Evaluation | Per stage, per type, significance | Bootstrap intervals; failure analysis of the worst queries |
| Latency | Per configuration | Per stage, with percentiles |
| Honesty | Reports what did not work | Explains why, with measurements |

## Stretch goals

- **A pretrained cross-encoder.** With the user's agreement to the download, rerank with a small pretrained cross-encoder and compare with the feature reranker.
- **Query routing.** Different fusion weights for queries with and without codes.
- **A public benchmark.** With the user's agreement to the download, run the pipeline on BEIR SciFact with a pretrained embedding model.
- **An LLM reranker** on the top 10 for a sample of queries, with the cost per query reported.

## Reference solution

[solution/p11_pipeline.py](solution/p11_pipeline.py), tested by [solution/test_p11_pipeline.py](solution/test_p11_pipeline.py). Open it after yours meets the bar.

```
nDCG@10 on 720 test queries (products never used for training or tuning):
pipeline                            all  keyword  paraphrase   code  ms/query
BM25 (code-aware)                 0.434    0.707       0.111  0.483      0.63
embeddings                        0.722    0.729       0.729  0.710      0.67
RRF, BM25 weight 0.05             0.723    0.728       0.688  0.752      0.72
RRF, equal weights                0.617    0.733       0.378  0.741      0.72
weighted fusion, alpha 0.8        0.758    0.721       0.707  0.846      1.13
weighted fusion + reranker        0.837    0.775       0.768  0.969      1.42

final pipeline vs BM25 (code-aware): +0.403, p = 0.0002
final pipeline vs embeddings: +0.115, p = 0.0002
final pipeline vs weighted fusion, alpha 0.8: +0.079, p = 0.0002
```

What the stages contribute:

- **Weighted fusion** adds 0.036 over embeddings alone, almost all on code queries (0.710 to 0.846), where the code-aware BM25 matches the exact model code.
- **The reranker** adds 0.079 more, and is the only stage that improves every query type: it combines "the query names this product" and "the exact code matches" with the retrieval scores, which no fixed fusion formula can do.
- **Equal-weight RRF loses 0.105** against embeddings alone: it gives BM25, which is nearly useless on paraphrases, an equal vote. Tuned, it gives BM25 a weight of 0.05 and merely ties embeddings. This is why the brief requires both fusion methods, measured.
- **The whole pipeline costs 1.42 ms per query** here: small, because the collection is small and the reranker is a linear model. A cross-encoder reranker would dominate the latency budget.

A note on the brief itself: the project catalogue originally asked for RRF and a cross-encoder. Lessons 7.7 and 7.8 measured both on this data: equal-weight RRF lowered quality, and a small cross-encoder trained from scratch did not beat the first stage. The brief was changed to require the measurements, not the methods.
