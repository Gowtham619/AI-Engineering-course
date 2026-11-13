# 2.10 Approximate nearest neighbour structures

**Time:** about 4 hours. **Prerequisites:** 1.8, 2.3, 2.6, 2.7.

**After this lesson you can:**

- Explain why exact nearest-neighbour search stops scaling, and what "approximate" buys
- Describe how LSH, IVF and HNSW each avoid comparing with every vector
- Measure an index by recall and by how much of the data it examines
- Tune the main parameter of each structure and predict its effect

## Why it matters

Every RAG system, semantic search feature and recommendation engine asks the same question: which stored vectors are closest to this one? Lesson 1.8 answered it by comparing the query with every vector. That is exact, and at a few hundred thousand vectors it is still fast. At a hundred million it is not.

Vector databases exist to answer that question without looking at everything. Their settings (`nprobe`, `ef_search`, `M`) are meaningless unless you know the structure underneath. This lesson builds simplified versions of the three main structures so those settings become things you can reason about. Lesson 7.5 uses the real libraries.

## Concept

### The trade

Exact search costs O(n × d) per query for `n` vectors of dimension `d`. Tree structures that work in two or three dimensions, such as KD-trees, fail in the hundreds of dimensions that embeddings have: almost every branch has to be explored, and they end up slower than brute force.

So practical systems give up exactness. An **approximate nearest neighbour** (ANN) index returns most of the true nearest neighbours, most of the time, while examining a small fraction of the data. It is judged on two numbers:

- **Recall@k**: of the true `k` nearest neighbours, what fraction did the index return? Recall of 0.95 at `k = 10` means that on average it finds 9.5 of the real top 10.
- **Cost**: how much work per query. Here we measure the fraction of vectors compared; in production it is latency and memory.

Every ANN index has a parameter that moves along this curve: more work, higher recall. There is no free setting, only a choice of where to sit.

### Idea 1: hash similar vectors into the same bucket (LSH)

Ordinary hashing scatters similar inputs. **Locality-sensitive hashing** does the opposite: similar vectors should get the same key.

Draw a random hyperplane through the origin. It splits space in two, and each vector gets one bit: which side it is on. Two vectors pointing in nearly the same direction are rarely separated by a random plane. Use `b` planes and each vector gets a `b`-bit key; vectors with the same key share a bucket.

At query time, compute the query's key, look in that bucket only, and rank those candidates exactly.

One table misses any neighbour that happens to fall just across one of the planes. So build several tables with different random planes and take the union of the query's buckets. More tables raise recall and cost memory. More bits per table make buckets smaller and more precise, and misses more likely.

### Idea 2: cluster, then search only nearby clusters (IVF)

The **inverted file index** partitions the vectors into clusters with k-means. Each cluster has a centre (centroid) and a list of its members, an inverted list, as in lesson 2.9 but keyed by cluster instead of by word.

At query time, compare the query with the centroids, which are few, pick the closest `nprobe` clusters, and scan only their members.

With 64 clusters and `nprobe = 1` you scan about 1/64 of the data. The risk is at the boundaries: a query near the edge of its cluster may have true neighbours in the cluster next door. Raising `nprobe` checks more neighbouring clusters. At `nprobe` equal to the number of clusters, it is brute force again.

### Idea 3: walk a graph towards the query (HNSW)

Connect every vector to some of its nearest neighbours, forming a graph. To search, start at an entry node and repeatedly move to whichever neighbour is closer to the query. This is greedy graph search, using lesson 2.7's traversal and lesson 2.6's heap.

Pure greedy descent gets stuck in a local minimum, so the search keeps a list of the best `ef` nodes found so far and keeps expanding the closest unexplored one until nothing unexplored can improve the list. Larger `ef` explores more and finds more.

**HNSW** (hierarchical navigable small world) adds layers on top: sparse upper layers with long links for crossing the space quickly, and a dense bottom layer for precision, like motorways above local streets. This lesson implements the bottom layer, which is where the search behaviour comes from.

How neighbours are chosen matters more than you would expect, as the code below shows.

### Comparison

| | LSH | IVF | HNSW |
|---|---|---|---|
| Idea | Hash similar vectors together | Search the nearest clusters | Walk a neighbour graph |
| Query-time knob | Number of tables | `nprobe` | `ef` (`ef_search`) |
| Build-time knobs | Bits per table | Number of lists | `M`, `ef_construction` |
| Build cost | Low | Medium: k-means | High |
| Memory beyond the vectors | Tables | Small | Large: the graph |
| Recall for a given cost | Lowest | Good | Best |
| Typical use today | Rare for dense embeddings | Very large collections, with compression | The default in most vector databases |

## Build it from scratch

[ann_structures.py](ann_structures.py) implements all three on NumPy. Run the comparison:

```bash
uv run python tracks/02-dsa/lessons/10-approximate-nearest-neighbour-structures/ann_structures.py
```

```
5,000 vectors, 100 queries, top 10

index                         recall  scanned
exact (brute force)             1.00   100.0%
LSH, 8 tables x 10 bits         0.89     3.6%
IVF, 64 lists, nprobe=1         0.89     2.5%
IVF, 64 lists, nprobe=4         1.00     7.5%
IVF, 64 lists, nprobe=16        1.00    25.9%
NSW, m=8, ef=10                 0.77     2.8%
NSW, m=8, ef=50                 1.00     4.2%
```

Read each index's rows top to bottom: more work, higher recall. The graph reaches full recall on this data after examining 4.2% of the vectors.

**LSH** turns a vector into a bucket key with one matrix product:

```python
key = int(((planes @ query) > 0) @ self._weights)   # signs -> bits -> one integer
```

**IVF** runs a few rounds of k-means, then at query time ranks the centroids and gathers the members of the nearest lists:

```python
nearest_lists = np.argsort(distances(query, self.centroids))[:nprobe]
candidates = [doc_id for c in nearest_lists for doc_id in self.lists[c]]
```

**The graph search** keeps two heaps: the closest unexplored node, and the best `ef` found so far.

```python
while to_visit:
    d, node = heapq.heappop(to_visit)
    if len(best) >= ef and d > -best[0][0]:
        break     # the closest unexplored node is worse than everything we hold
    ...
```

### The detail that made it work

The first version of this graph linked each new vector to its `m` nearest neighbours, which is the obvious thing to do. On this clustered data it reached a recall of only 0.67 at `ef = 50`. The cause: when every link goes to the nearest vectors, all links stay inside a cluster. The graph breaks into islands, and a search that starts on the wrong island cannot reach the right one.

HNSW's fix is a selection rule: keep a candidate neighbour only if it is closer to the new vector than to any neighbour already chosen. That rejects candidates that are all bunched in one direction and keeps links that point different ways.

```python
if not chosen or distances(self.data[candidate], self.data[chosen]).min() > d:
    chosen.append(candidate)
```

With that one rule, recall at `ef = 50` went from 0.67 to 1.00. It is a good reminder that graph quality, not just search effort, decides what an index can find, and that real embeddings are clustered, so test on clustered data.

One more thing the code makes concrete: the queries are held out from the same generated set as the data. An earlier draft generated queries separately, which put them in different regions of space from the data, and every index looked broken. Evaluate retrieval with queries that resemble real ones.

## In production

- **Libraries.** FAISS provides IVF, HNSW and compressed variants. `hnswlib` is a fast standalone HNSW. `pgvector` adds both to Postgres. Qdrant, Weaviate, Milvus and OpenSearch use HNSW by default.
- **HNSW parameters.** `M` (links per node) and `ef_construction` are fixed at build time and set the graph's quality and memory. `ef_search` is tuned per query. Typical starting points: `M` 16-32, `ef_construction` 100-200.
- **IVF parameters.** A common starting point is the number of lists near the square root of the number of vectors, then tune `nprobe`.
- **Compression.** At hundreds of millions of vectors, memory dominates. Product quantization and scalar quantization store compressed vectors and trade some recall for a large reduction in memory; IVF-PQ is the classic combination.
- **Filtering.** Real queries carry conditions such as "only this customer's documents". Filtering after the search can leave too few results; filtering before can break the graph walk. Vector databases differ most in how they handle this.
- **Updates.** HNSW handles inserts well and deletes poorly. IVF centroids go stale as data drifts and need retraining.
- **Do you need an index at all?** Up to roughly a hundred thousand vectors, brute force with NumPy is exact, simple and takes milliseconds. Add an index when measurements say so.

## Pitfalls

- **Assuming the vector database returns the true nearest neighbours.** It returns approximately the nearest. Measure recall against brute force on a sample.
- **Tuning for speed without measuring recall.** A lower `ef` or `nprobe` always looks faster; the missing results are invisible unless you compare.
- **Evaluating with queries unlike production queries.** Recall depends on where queries fall.
- **Benchmarking on uniform random vectors.** They have no cluster structure and behave unlike embeddings.
- **Blaming the index for bad retrieval.** If brute-force results are irrelevant too, the problem is the embedding model or the chunking, not the index.
- **Changing the embedding model without rebuilding.** Vectors from different models are not comparable.
- **Mismatched distance.** An index built for cosine similarity queried with unnormalized vectors under Euclidean distance gives different neighbours.

## Exercises

See [exercises.md](exercises.md). Solutions: [ann_structures_solutions.py](ann_structures_solutions.py).

## Quiz

1. What two numbers describe an ANN index's performance?
2. In LSH, what does adding more tables do? More bits per table?
3. What does `nprobe` control, and what happens when it equals the number of lists?
4. What does `ef` control in a graph search?
5. Why did linking each vector to its plain nearest neighbours give poor recall on clustered data?
6. Below roughly what size is brute force usually good enough?

<details>
<summary>Answers</summary>

1. Recall and cost (work, latency or memory per query).
2. More tables raise recall at the cost of memory and candidates. More bits make buckets smaller: fewer candidates, lower recall per table.
3. How many clusters are scanned. At the number of lists it becomes an exact brute-force search.
4. How many of the best candidates the search keeps and explores; higher means more work and higher recall.
5. All links stayed inside clusters, so the graph split into islands that a search could not cross.
6. Around a hundred thousand vectors, depending on dimension and latency needs.

</details>

## Interview questions

1. **Why approximate search, and what is given up?** Exact search is linear in the collection size; ANN trades a little recall for orders of magnitude less work. State how you would measure the loss.
2. **Explain how HNSW works.** A layered graph of neighbour links; greedy descent through sparse layers, then a best-first search with a candidate list of size `ef` on the bottom layer; `M` and `ef_construction` at build time.
3. **IVF or HNSW?** HNSW for the best recall and latency when memory allows; IVF, usually with product quantization, for very large collections where memory is the limit; brute force for small ones.
4. **Search quality dropped after you lowered latency. What happened and how do you confirm it?** A search parameter was reduced, lowering recall. Compare index results with exact results on sampled queries, then plot recall against latency and choose a point deliberately.
5. **How do metadata filters interact with vector search?** Post-filtering can under-fill results, pre-filtering can be slow or break graph traversal; mention over-fetching and filter-aware indexes.
6. **Users say semantic search returns irrelevant results. Where do you look?** Run exact search first. If exact results are also bad, look at the embedding model, chunking and query formulation; if exact is good and the index is not, raise recall.
