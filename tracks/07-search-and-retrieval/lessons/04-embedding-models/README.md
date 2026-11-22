# 7.4 Embedding models

**Time:** about 4 hours. **Prerequisites:** 3.2, 4.10, 5.4, 7.1. **Needs:** `uv sync --group dl` for the trained model; the LSA part runs on numpy alone.

**After this lesson you can:**

- Explain how an embedding model turns text into vectors where similar meanings are close
- Train a bi-encoder with a contrastive loss and in-batch negatives
- Explain what hard negatives, temperature and dimension do
- Choose and benchmark an embedding model for your own data

## Why it matters

Keyword search matches words. People and documents use different words for the same thing: lesson 7.1 showed BM25 at 0.113 nDCG@10 on paraphrased queries, and lesson 7.3 could fix that only by writing synonym rules by hand. **Embedding models** learn those relationships from data. A query and a document become vectors, and search becomes finding the nearest vectors (lesson 7.5).

Embedding search is the default retrieval method of RAG systems, and choosing an embedding model is one of the first decisions in building one. This lesson trains one from scratch, small enough to run in seconds, so that the choices behind real models (bi-encoder, contrastive loss, negatives, temperature, dimension) are concrete rather than names on a leaderboard.

## Concept

### Text as vectors

An embedding model maps a piece of text to a fixed-length vector, typically 256 to 4,096 numbers, normalized to unit length. Relevance becomes geometry: the score of a document for a query is the **cosine similarity** of their vectors, which for unit vectors is just the dot product.

### Two ways to get vectors

- **From co-occurrence (unsupervised).** Words used in similar contexts get similar vectors. Latent semantic analysis (LSA) factorizes the term-document matrix with an SVD (lesson 3.2); word2vec and its successors learn from word windows. No labels needed.
- **From pairs (supervised, contrastive).** Show the model pairs that should be close, such as a question and its answer, and train it to place them together and everything else apart. This is how every strong modern embedding model is trained, usually after pretraining as an encoder (lesson 5.4).

### The bi-encoder

A **bi-encoder** encodes the query and the document separately, with the same network, and compares the vectors. That separation is what makes it fast: every document is encoded once, at index time, and a query needs one encoding plus a nearest-neighbour search. (A **cross-encoder** reads query and document together and is more accurate but cannot pre-compute anything; it is used for reranking, lesson 7.8.)

### The contrastive loss

For a batch of `B` (query, document) pairs, encode all of them and compute the `B × B` matrix of similarities. Each query's own document is the right answer; the other `B - 1` documents in the batch are **in-batch negatives**. The loss is cross-entropy over each row:

```
loss = cross_entropy( (Q · Dᵀ) / temperature, the diagonal )
```

This is called InfoNCE. One batch of 64 pairs gives each query 63 negatives for free.

- **Temperature** scales the similarities before the softmax. Low temperature makes the loss focus on the hardest negatives; too low and training is unstable or overfits; too high and the model barely separates anything.
- **Hard negatives** are documents that look relevant and are not: same product, wrong topic. Random negatives are easy to tell apart; hard ones teach the fine distinctions that matter.
- **False negatives**: if two queries in a batch share a document, that document is wrongly a negative for one of them. Deduplicate.

### What embeddings are bad at

- **Exact identifiers and rare terms**: model numbers, error codes, names never seen in training. A vector cannot hold every string precisely.
- **Negation and precise constraints**: "phones *without* a headphone jack".
- **Out-of-domain text**: a model trained on web text may embed legal or medical jargon poorly.
- **Long documents**: one vector for a long text blurs its parts. Chunk first (Track 8).

These are exactly where BM25 is strong, which is why hybrid search (lesson 7.7) usually beats either alone.

## Build it from scratch

[embeddings.py](embeddings.py) has both kinds of model.

```bash
uv run --group dl python tracks/07-search-and-retrieval/lessons/04-embedding-models/embeddings.py
```

**LSA** is a TF-IDF matrix and an SVD, keeping the top 64 directions.

**The bi-encoder** is deliberately small, 41,280 parameters: word embeddings, a small feed-forward layer, mean pooling, and normalization. Words never seen in training are hashed into 256 shared slots, so an unseen model code still gets a vector. The training loop:

```python
q = model(pad([vocab.encode(t) for t, _ in batch]))                 # B queries
d = model(pad([vocab.encode(bench.docs[i]) for i in doc_ids]))       # their documents (plus hard negatives)
targets = torch.tensor([doc_ids.index(doc) for _, doc in batch])
loss = F.cross_entropy(q @ d.T / temperature, targets)
```

It trains on the 720 queries about the 24 **training** products, and is tested on queries about the 24 **test** products, which it never saw. Any gain on paraphrases therefore comes from learned word relationships, not memorized products.

### Results

```
nDCG@10 on 720 test queries about products never seen in training:
model                               all  keyword  paraphrase   code
BM25                              0.420    0.707       0.113  0.441
LSA, 64 dimensions                0.357    0.690       0.074  0.308
bi-encoder, in-batch negatives    0.622    0.691       0.676  0.498
bi-encoder, + hard negatives      0.628    0.693       0.689  0.501
tuned on dev: 128 dims, T = 0.2   0.722    0.729       0.729  0.710
```

- **The bi-encoder solves the paraphrase problem**: 0.113 to 0.676, learned from pairs in about six seconds of training. "charge duration" and "battery life" end up close because training queries used one phrasing and their documents the other.
- **It does not beat BM25 on keyword queries.** When the words match, matching words is hard to beat.
- **LSA is worse than BM25.** It learns from words that occur in the same documents, and in this collection the alternative phrasings never do: each article uses one. LSA cannot learn a relationship its data does not contain. Real text has more overlap, and LSA does better there, but the lesson stands: unsupervised similarity is only as good as the co-occurrence behind it.
- **Hard negatives** help slightly. Their value grows with harder data than this.

### Tuning, honestly

The first two bi-encoder rows used settings chosen before any experiment (64 dimensions, temperature 0.05). The solutions sweep them on the **development** products:

```
dimensions -> dev nDCG@10: [(8, 0.413), (16, 0.518), (32, 0.577), (64, 0.632), (128, 0.685)]
temperature -> dev nDCG@10: [(0.01, 0.561), (0.05, 0.632), (0.2, 0.695), (1.0, 0.638)]
training pairs -> dev paraphrase nDCG@10: [(72, 0.337), (180, 0.547), (360, 0.646), (720, 0.681)]
```

The best choices from development, 128 dimensions and temperature 0.2, were then run once on the test set: the last row of the results table, 0.722. Choosing on development and confirming on test is what keeps that number honest (lesson 6.7).

More training pairs keep helping. That is the main reason real embedding models are trained on hundreds of millions of pairs.

### Unseen identifiers

The nearest articles to "LU-7064 firmware update", where "LU-7064" was never seen in training:

```
  About firmware update
  About system patch
  About software upgrade
  Lumen laptop: software upgrade
  Orbit watch: system patch
```

The model knows the *topic* perfectly: all five are about updates, under three different phrasings. It mostly does not know the *product*. It found the Lumen laptop once, by luck: the code is hashed into the same slot in the query and in the document. BM25 matches the code exactly. This is the case for hybrid search.

### A caution about these numbers

This benchmark is generated from templates, so its paraphrases are cleaner than real ones: a fixed set of phrasings per topic. Real language is far more varied, and real paraphrase retrieval is harder. The *direction* of every result here matches what is found on real benchmarks; the sizes will not.

## In production

- **Start from a pretrained model.** Open models (the sentence-transformers family, BGE, E5, GTE, Nomic and others) or an embedding API from a model provider. Do not train from scratch.
- **Benchmark on your own queries.** Public leaderboards such as MTEB rank models on averages across many tasks; your domain may rank them differently. Build a few hundred judged queries (lesson 7.1) and compare two or three candidates.
- **Fine-tune when your domain is unusual** and you have pairs: from search logs (query, clicked document), from FAQ data, or synthesized by an LLM (lesson 5.9). A few thousand pairs with hard negatives often give a large gain.
- **Mind the details**: some models need prefixes such as `query:` and `passage:`; some expect normalization; maximum input length varies, and longer text is silently truncated.
- **Dimension and cost.** Vectors are stored and searched for every document. 1,024 floats is 4 KB per document; 100 million documents is 400 GB. Smaller dimensions, quantization (lesson 7.5) and models trained to be truncated (Matryoshka embeddings) all reduce it.
- **Re-embedding is a migration.** Changing the model means re-encoding every document; vectors from different models are not comparable. Store the model name and version with every vector.

## Pitfalls

- **Choosing by leaderboard** instead of by your own evaluation.
- **Mixing vectors from two models**, or from two versions of one.
- **Forgetting query and passage prefixes** where the model requires them.
- **Embedding long documents whole.**
- **Expecting embeddings to match identifiers.**
- **Tuning on the test set.**
- **False negatives in contrastive training** from duplicate documents in a batch.

## Exercises

See [exercises.md](exercises.md). Solutions: [embeddings_solutions.py](embeddings_solutions.py).

## Quiz

1. What does a bi-encoder do, and why is it fast at search time?
2. What are in-batch negatives?
3. What does the temperature in InfoNCE control?
4. Why did LSA fail to learn that "charge duration" means "battery life"?
5. Why do embeddings struggle with model codes?
6. Why must all documents be re-embedded when the model changes?

<details>
<summary>Answers</summary>

1. It encodes queries and documents separately with one network and compares the vectors; documents are encoded once in advance, so a query costs one encoding and a nearest-neighbour search.
2. The other documents in the training batch, used as wrong answers for each query.
3. How sharply the softmax separates similarities: low temperature concentrates on the hardest negatives; too low is unstable, too high separates weakly.
4. The phrasings never occur in the same documents, so co-occurrence carries no evidence that they are related.
5. A code unseen in training has no learned vector, and a vector cannot preserve arbitrary strings exactly.
6. Vectors from different models live in different spaces; their similarities are meaningless.

</details>

## Interview questions

1. **How are modern embedding models trained?** Pretrained encoders fine-tuned contrastively on large sets of (query, positive) pairs with in-batch and hard negatives, often in several stages.
2. **How would you choose an embedding model for a new search product?** Build a judged query set from real traffic, shortlist models by size, cost and language, evaluate recall@k and nDCG on the set, and weigh latency and storage.
3. **When would you fine-tune an embedding model?** When your domain's vocabulary or notion of relevance differs from general web text and you have or can generate pairs; measure against the base model.
4. **What are hard negatives, and where do you get them?** Documents that are similar but not relevant, mined from BM25 or the current model's top results; checked for false negatives.
5. **Embedding search misses exact product codes. What do you do?** Add keyword search and combine (hybrid), or a dedicated exact-match field for identifiers.
6. **How do embedding dimension and storage trade off?** Storage and search cost grow linearly with dimension; use smaller or truncatable models, or quantize, and measure the quality loss.
