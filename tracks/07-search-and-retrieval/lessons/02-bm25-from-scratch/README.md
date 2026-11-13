# 7.2 BM25 from scratch

**Time:** about 3 hours. **Prerequisites:** 2.6 Heaps and top-k, 2.9 Tries and inverted indexes, 7.1 Information retrieval basics.

**After this lesson you can:**

- Build an inverted index and explain why it makes search fast
- Write the BM25 formula from memory and say what each part does
- Compute a BM25 score by hand
- Choose `k1` and `b` for a corpus, and say when BM25 beats embeddings

## Why it matters

BM25 is the ranking function behind Elasticsearch, OpenSearch, Lucene and most "keyword search" you have used. It is three decades old and still the baseline every new retriever is measured against, because it is fast, needs no training, and is very hard to beat on exact matches: product codes, error messages, names, rare technical terms.

For an AI engineer it matters twice. First, production RAG systems almost always run BM25 next to vector search and fuse the two (lesson 7.7), because embeddings miss exact terms and BM25 misses paraphrases. Second, "explain BM25" and "why hybrid search" are standard interview questions.

## Concept

### The problem

Given a query and a pile of documents, return the documents most likely to be relevant, best first. Three intuitions get you to BM25:

1. A document that contains a query term more often is probably more relevant, but with diminishing returns. Ten mentions is not ten times better than one.
2. A rare term tells you more than a common one. Matching "mat" matters more than matching "the".
3. A long document contains more of everything. A match in a short document is stronger evidence than the same match in a long one.

### The inverted index

Scanning every document for every query is too slow. An inverted index maps each term to the documents that contain it, with the count:

```
"cat" -> {d1: 1, d2: 2}
"mat" -> {d1: 1}
```

This mapping is called a posting list. To answer a query you only read the posting lists of its terms, so documents that share no term with the query are never touched.

### The formula

For a query `q` and a document `d`, sum over the query terms `t`:

```
score(q, d) = Σ  idf(t) · tf · (k1 + 1) / (tf + k1 · (1 − b + b · len(d) / avg_len))
```

- `tf` is how many times `t` occurs in `d`.
- `idf(t) = ln(1 + (N − n + 0.5) / (n + 0.5))`, where `N` is the number of documents and `n` the number that contain `t`. This is intuition 2.
- `k1` (default 1.2) sets how quickly repeated terms stop adding score. This is intuition 1.
- `b` (default 0.75) sets how much document length matters: 0 ignores it, 1 normalizes fully. This is intuition 3.

### Worked example

Three documents, after lowercasing and stripping punctuation:

| ID | Text | Length |
|---|---|---|
| d1 | the cat sat on the mat | 6 |
| d2 | the dog chased the cat around the garden and the cat escaped | 12 |
| d3 | dogs and cats are popular pets | 6 |

`N = 3`, average length `= 8`. The query is `cat mat`.

**IDF.** "cat" is in 2 documents, "mat" in 1:

```
idf(cat) = ln(1 + 1.5 / 2.5) = 0.470
idf(mat) = ln(1 + 2.5 / 1.5) = 0.981
```

"mat" is worth about twice as much as "cat". Note that d3 says "cats", not "cat", so it does not match; that is what stemming fixes (lesson 7.3).

**Length normalization** is `1 − b + b · len / avg_len`: 0.8125 for d1 (shorter than average) and 1.375 for d2 (longer).

**Scores.**

| Term | d1 | d2 |
|---|---|---|
| cat | 0.470 · 1 · 2.2 / (1 + 1.2 · 0.8125) = 0.524 | 0.470 · 2 · 2.2 / (2 + 1.2 · 1.375) = 0.567 |
| mat | 0.981 · 1 · 2.2 / (1 + 1.2 · 0.8125) = 1.093 | 0 |
| **Total** | **1.616** | **0.567** |

d1 wins because it matches the rarer term. Look at the "cat" row too: d2 mentions "cat" twice but scores only slightly higher than d1's single mention, because d2 is long.

### Saturation

With length normalization off (`b = 0`) and `k1 = 1.2`, the term-frequency part of the score grows like this:

| tf | 1 | 2 | 3 | 5 | 10 | 100 |
|---|---|---|---|---|---|---|
| tf · (k1 + 1) / (tf + k1) | 1.00 | 1.38 | 1.57 | 1.77 | 1.96 | 2.17 |

It can never exceed `k1 + 1 = 2.2`. This is the main improvement over plain TF-IDF, where a document that repeats a word 100 times gets 100 times the score.

## Build it from scratch

The implementation is in [bm25.py](bm25.py), about 90 lines with no dependencies. The tests in [test_bm25.py](test_bm25.py) check it against the hand calculation above. Run them from the repo root:

```bash
uv run pytest tracks/07-search-and-retrieval
```

**Indexing** stores exactly what the formula needs: term counts per document, each document's length, and the total length for the average.

```python
def add(self, doc_id, text):
    tokens = tokenize(text)
    self.doc_len[doc_id] = len(tokens)
    self.total_len += len(tokens)
    for term, tf in Counter(tokens).items():
        self.postings[term][doc_id] = tf
```

**Scoring one term** is the formula, line for line:

```python
def term_score(self, term, doc_id):
    tf = self.postings.get(term, {}).get(doc_id, 0)
    if tf == 0:
        return 0.0
    norm = 1 - self.b + self.b * self.doc_len[doc_id] / self.avg_doc_len
    return self.idf(term) * tf * (self.k1 + 1) / (tf + self.k1 * norm)
```

**Searching** walks the posting list of each query term and accumulates scores, then takes the top `k` with a heap (lesson 2.6) instead of sorting everything:

```python
def search(self, query, k=10):
    scores = defaultdict(float)
    for term in tokenize(query):
        for doc_id in self.postings.get(term, ()):
            scores[doc_id] += self.term_score(term, doc_id)
    return heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
```

Two things to notice. IDF and the average length are computed at query time from current statistics, so adding a document changes other documents' scores. And the tokenizer is part of the ranking function: the same tokenizer must run on documents and queries, or terms will not match.

## In production

You will rarely ship your own BM25. What changes in the real tools:

- **Lucene, Elasticsearch, OpenSearch** use the same formula with the same defaults (`k1 = 1.2`, `b = 0.75`). They add analyzers (stemming, stop words, synonyms), compressed posting lists, and algorithms such as WAND that skip documents which cannot reach the top `k`. Lucene also drops the constant `(k1 + 1)` factor, which changes scores but not order.
- **Postgres** full-text search ranks with `ts_rank`, which is not BM25. BM25 in Postgres needs an extension.
- **In Python**, `rank_bm25` is the simple in-memory option and `bm25s` is a much faster one that precomputes scores into sparse matrices.
- **Multiple fields** (title, body) are handled by BM25F, which weights term frequencies per field before saturation, or more commonly by scoring fields separately and adding boosted scores.

Tuning: lower `b` when document length is not a sign of dilution (for example short, uniform product titles); raise `k1` when repetition is meaningful (long technical documents). Tune on a labelled query set with nDCG (lesson 7.1), never by eye.

| Use BM25 when | Use embeddings when |
|---|---|
| Queries contain exact identifiers, codes, names, rare terms | Queries paraphrase the documents |
| You have no training data and need a strong baseline today | Vocabulary differs between queries and documents |
| You need explainable scores and cheap, CPU-only serving | Queries and documents are in different languages |

In practice, use both and fuse them.

## Pitfalls

- **Different tokenization for documents and queries.** Symptom: obvious matches return nothing. Check by tokenizing both and comparing.
- **Comparing scores across queries or indexes.** BM25 scores are not probabilities and have no fixed range; a score of 5 for one query says nothing about a 5 for another. Do not apply a fixed score threshold.
- **Variants disagree.** The original Okapi IDF, `ln((N − n + 0.5) / (n + 0.5))`, goes negative for terms in more than half the documents. Libraries fix this differently, so the same corpus gives different scores in different tools. Always check which variant you have.
- **Statistics from a tiny or sharded index.** IDF computed on a few documents, or separately per shard, is noisy and makes rankings inconsistent.
- **Stale statistics after deletes.** If deleted documents still count toward `N`, `n` or the average length, scores drift. Exercise 2 deals with this.

## Exercises

See [exercises.md](exercises.md). Solutions are in [bm25_solutions.py](bm25_solutions.py), tested by [test_bm25_solutions.py](test_bm25_solutions.py).

## Quiz

1. What does an inverted index map from and to?
2. What happens to the score as `tf` goes to infinity?
3. What does `b = 0` do?
4. A term appears in every document. Is its IDF in this lesson's formula zero, negative or positive?
5. Why does adding a document change the scores of other documents?
6. Why use a heap in `search` instead of sorting?

<details>
<summary>Answers</summary>

1. From each term to the documents containing it, with the term's count in each.
2. The term's contribution approaches `idf · (k1 + 1)` and never exceeds it.
3. It switches off length normalization, so document length no longer affects the score.
4. Small but positive: `ln(1 + 0.5 / (N + 0.5))`. The original Okapi form would be negative.
5. `N`, the document frequencies and the average length all change, and every score depends on them.
6. Finding the top `k` of `m` candidates with a heap costs O(m log k) instead of O(m log m), and `k` is usually tiny.

</details>

## Interview questions

1. **Explain BM25 and how it improves on TF-IDF.** Cover term-frequency saturation, length normalization, IDF, and the two parameters.
2. **Why would you add BM25 to a system that already has vector search?** Exact-match and rare-term queries, no training needed, cheap; then describe fusion.
3. **What do `k1` and `b` control, and how would you tune them?** Saturation and length normalization; a labelled query set and a ranking metric, not intuition.
4. **How does an inverted index answer a query without scanning every document?** Posting lists, term-at-a-time accumulation, top-k with a heap; mention skipping algorithms such as WAND for scale.
5. **A user searches for "running shoes" and a document about "run shoe" is not returned. Why, and what do you do?** Tokenization and analysis: stemming or lemmatization, applied identically to documents and queries, and its precision cost.
6. **Can you use a BM25 score threshold to decide whether a result is relevant?** No: scores are query- and corpus-dependent. Use rank-based cut-offs or a reranker.

## Further reading

- Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond" (2009)
- Apache Lucene documentation for `BM25Similarity`
- Kamphuis et al., "Which BM25 Do You Mean? A Large-Scale Reproducibility Study of Scoring Variants" (2020)
