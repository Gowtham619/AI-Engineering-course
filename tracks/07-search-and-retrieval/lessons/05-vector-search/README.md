# 7.5 Vector search

**Time:** about 3 hours. **Prerequisites:** 2.10, 7.4. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Decide between exact and approximate nearest-neighbour search for a given collection
- Compress vectors with float16, int8, binary and product quantization, and measure what it costs in search quality
- Tune IVF and HNSW parameters for a recall and latency target
- Estimate memory for a vector index at scale

## Why it matters

Lesson 7.4 turned text into vectors. Search now means finding the vectors nearest a query vector, millions or billions of times a day. At small scale this is one matrix product. At large scale, the vectors no longer fit in memory, and comparing against every one of them takes too long.

Two techniques make it practical, and both trade accuracy for resources. **Approximate indexes** (lesson 2.10 built graph and cluster indexes) examine only some of the vectors. **Quantization** stores each vector in far fewer bytes. The engineering skill is measuring what that trade costs in the only currency that matters: whether users still get the right documents.

## Concept

### Exact search

With unit-length vectors, cosine similarity is a dot product, and exact search over `n` vectors is one matrix-vector product followed by picking the top `k`. It returns the true nearest neighbours, needs no index, and handles updates trivially. With optimized linear algebra it is fast for surprisingly large collections. **Use it until you have measured that you cannot.**

### Approximate search

Approximate nearest-neighbour (ANN) indexes skip most of the collection:

- **IVF (inverted file)**: cluster the vectors with k-means into `n_lists` lists; at query time, search only the `nprobe` lists whose centroids are nearest. Recall and cost both rise with `nprobe`. A common start is `n_lists` near `sqrt(n)`.
- **HNSW (hierarchical navigable small world)**: a graph in which each vector links to its near neighbours, in layers of decreasing density, searched greedily from the top. Its parameters: `M`, links per node (memory and quality); `ef_construction`, effort while building; `ef_search`, the size of the candidate list while searching, the main recall-latency dial. Lesson 2.10 built its core.

HNSW is the default in most vector databases: fast, high recall, no training. It keeps the full vectors and a graph in memory, and deletions are awkward. IVF trains a clustering first and combines naturally with compression.

**Recall@k of an ANN index** means the share of the *exact* top k it returns, which is not the same as retrieval quality: a missed neighbour may have been irrelevant anyway.

### Quantization

| Representation | Bytes per 128-dim vector | How |
|---|---|---|
| float32 | 512 | The original |
| float16 | 256 | Half precision |
| int8 scalar | 128 | Each dimension mapped to 0..255 by its own range |
| Binary | 16 | One bit per dimension: its sign; compared by counting matching bits |
| Product quantization (PQ) | 8 to 32 | The vector cut into `m` pieces; each piece replaced by the ID of its nearest learned centroid |

Compressed search is approximate. The standard remedy is **rescoring**: search the compressed index for a shortlist (say 50 or 100 candidates), then re-rank the shortlist with full-precision vectors kept on disk or in cheaper memory. You get the memory of the compressed index and nearly the quality of the full one.

## Build it from scratch

[vector_search.py](vector_search.py) uses the course embedding model, `aicourse.embedder.CourseEmbedder`: the bi-encoder from lesson 7.4 with its tuned settings, saved to a small file and run with numpy, as you would load a downloaded model.

```bash
uv run python tracks/07-search-and-retrieval/lessons/05-vector-search/vector_search.py
```

Product quantization stores a byte per piece and scores a query with lookup tables, without ever decompressing:

```python
tables = [queries[:, i * self.sub:(i + 1) * self.sub] @ c.T for i, c in enumerate(self.centroids)]
return sum(tables[i][:, codes[:, i]] for i in range(self.m))
```

### Part 1: what compression costs in search quality

The benchmark's 810 documents, 720 test queries:

```
representation                      bytes  neighbour recall@10  nDCG@10
float32, exact                        512                1.000    0.722
float16                               256                1.000    0.722
int8 scalar                           128                0.996    0.723
binary (1 bit per dimension)           16                0.729    0.667
binary, top 50 rescored                16                0.996    0.723
PQ, 16 sub-vectors x 6 bits            12                0.779    0.713
PQ, top 50 rescored                    12                1.000    0.723
```

- **float16 and int8 are free here**: identical quality at a half and a quarter of the memory. int8's 0.723 above float32's 0.722 is noise.
- **Binary and PQ alone lose neighbours**, but notice the two columns disagree. Binary finds only 73% of the exact neighbours yet keeps 92% of the nDCG, because many of the "lost" neighbours were not relevant documents. Measure quality, not only neighbour recall.
- **Rescoring restores everything**: 16 or 12 bytes per vector for the shortlist, full quality after re-ranking 50 candidates.

### Part 2: exact against IVF at scale

100,000 random clustered vectors in 128 dimensions:

```
exact search: 1.59 ms per query (batched), 51 MB of vectors
exact search, one query at a time: 3.25 ms per query
index      nprobe  recall@10  ms/query  bytes/vector
IVF             1      0.438      0.11           516
IVF             4      0.798      0.37           516
IVF            16      0.949      1.80           516
IVF            64      0.994      8.58           516
IVF-PQ          1      0.216      0.15            20
IVF-PQ         16      0.323      1.11            20
IVF-PQ, nprobe 16, top 100 rescored: recall@10 0.816, 1.16 ms per query
```

- **IVF's `nprobe` is a dial**: 0.44 recall at 0.11 ms up to 0.99 at 8.6 ms. Choose by target, not by default (exercise 1).
- **At 100,000 vectors, exact search is still competitive.** For one query at a time, IVF at 0.95 recall is barely faster than exact search, and exact search is perfect.
- **PQ on its own collapses on this data**: recall stops near 0.33 however many lists are searched. These synthetic vectors are random noise around cluster centres, so within a cluster everything is about equally close, and compression blurs the small differences that decide the top 10. Real embeddings have more structure, as part 1 shows, but the lesson is general: PQ quality depends heavily on the data, and **rescoring is not optional**.

How the two scale (a separate run, with `n_lists = sqrt(n)` and about one sixteenth of the lists searched):

```
  25000 vectors: exact 0.50 ms, IVF 0.22 ms, recall 0.758, build 0.3 s
 100000 vectors: exact 2.49 ms, IVF 1.39 ms, recall 0.945, build 0.8 s
 400000 vectors: exact 9.32 ms, IVF 6.43 ms, recall 0.989, build 2.0 s
```

Exact search grows linearly with the collection. IVF scans about a sixteenth of the vectors and yet is only 1.4 to 2.3 times faster. The algorithm is not at fault; the implementation is. Exact search is one call into optimized linear algebra; this IVF gathers candidate rows and loops in Python. Libraries such as FAISS implement the same algorithms in compiled code with vector instructions and reach the speed-ups the algorithm promises. Two lessons: algorithmic savings are only real when the implementation can realize them; and benchmark the library you will deploy, not a sketch.

A note on this run: its first attempt was killed for running out of memory at 400,000 vectors. The k-means step computed every distance at once through a three-dimensional array, about 8 GB. Computing distances in chunks with a matrix product (`|x - c|² = |x|² - 2 x·c + |c|²`) brought the peak to 1.5 GB and made index building three to four times faster.

### Memory at scale

From the solutions, 100 million 768-dimensional vectors:

```
float32   307.2 GB      float16 153.6 GB      int8 76.8 GB      binary 9.6 GB      PQ (16 bytes) 1.6 GB
```

This table decides architectures. Full-precision vectors for a large collection need several large machines; binary or PQ codes fit on one, with full vectors on disk for rescoring.

## In production

- **Use a library or database, not your own index.** FAISS, hnswlib, ScaNN and USearch are libraries; pgvector, Qdrant, Weaviate, Milvus, OpenSearch and Elasticsearch are databases built on these methods (lesson 7.6).
- **Start exact.** Below a few hundred thousand vectors, a flat index (exact search) is often fast enough and has perfect recall.
- **HNSW defaults** are commonly `M` 16 to 32, `ef_construction` 100 to 200, then raise `ef_search` until recall on your own queries meets the target.
- **Quantize with rescoring.** int8 is nearly always safe; binary and PQ need rescoring and checking. Some embedding models are trained to work well binarized; check the model's notes.
- **Measure on your own vectors and queries.** ANN recall varies widely with the data's structure, as part 2 showed.
- **Watch filtered searches.** A filter that removes most vectors can wreck graph-based search; lesson 7.6 covers it.

## Pitfalls

- **Building an ANN index before measuring exact search.**
- **Reporting neighbour recall as quality.** Measure nDCG or recall of relevant documents.
- **PQ or binary codes without rescoring.**
- **Default `nprobe` or `ef_search`** without checking recall.
- **Benchmarking a toy implementation** and drawing conclusions about the algorithm.
- **Forgetting memory for the graph or the full vectors** when sizing.
- **Mixing normalized and unnormalized vectors** with a dot-product index.

## Exercises

See [exercises.md](exercises.md). Solutions: [vector_search_solutions.py](vector_search_solutions.py).

## Quiz

1. When is exact search the right choice?
2. What do IVF's `n_lists` and `nprobe` control?
3. What is rescoring, and why does it matter for PQ and binary codes?
4. Binary codes kept 73% of the exact neighbours but 92% of the nDCG. How?
5. Why was IVF only about twice as fast as exact search here?
6. How much memory do 100 million 768-dimensional float32 vectors need?

<details>
<summary>Answers</summary>

1. When it is fast enough for the collection size and latency target, which with optimized linear algebra covers up to hundreds of thousands of vectors and beyond; it has perfect recall and no index to maintain.
2. `n_lists` is the number of clusters; `nprobe` the number searched per query. More probes give higher recall at higher cost.
3. Re-ranking a shortlist from a compressed index with full-precision vectors; it recovers almost all the accuracy lost to compression.
4. Many of the neighbours it missed were not relevant documents, so missing them did not lower retrieval quality.
5. The implementation: exact search is one optimized matrix product, while this IVF gathers rows and loops in Python. Compiled libraries realize the algorithm's savings.
6. About 307 GB.

</details>

## Interview questions

1. **Design vector search for 500 million documents.** Embed with a moderate dimension, quantize (PQ or binary) for the in-memory index, keep full vectors on disk for rescoring, shard across machines, tune recall on real queries, plan re-indexing for model changes.
2. **HNSW or IVF?** HNSW for high recall and low latency when memory allows; IVF, especially with PQ, when memory is the constraint or the collection is very large.
3. **How do you tune an ANN index?** Fix a recall target measured against exact search on real queries, then minimize latency and memory: sweep `ef_search` or `nprobe`, then quantization with rescoring.
4. **Your vector search recall dropped after adding filters. Why?** Filtering after the approximate search leaves too few results, and graph traversal can be cut off by filtered-out nodes; use filter-aware search or pre-filtering.
5. **What is product quantization?** Splitting vectors into sub-vectors, replacing each with the nearest of a learned set of centroids, and scoring with precomputed lookup tables.
6. **How do you know whether quantization hurt your search?** Compare retrieval metrics, not just neighbour recall, against full precision on a judged query set, with and without rescoring.
