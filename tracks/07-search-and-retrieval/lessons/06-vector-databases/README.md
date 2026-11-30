# 7.6 Vector databases

**Time:** about 3 hours. **Prerequisites:** 7.5. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Say what a vector database adds to a vector index
- Combine metadata filters with approximate search without silently losing results
- Handle updates, deletes and persistence, and keep vectors tied to the model that made them
- Choose between pgvector, a dedicated vector database and a search engine with vector support

## Why it matters

An index answers "which vectors are nearest". An application asks "which of *this customer's* documents, *published this year*, *in English*, are nearest, and keep the answer current as documents change". That is what a vector database is for: records with metadata, filters, inserts, updates and deletes, persistence, access control and replication around an approximate index.

The hard part is the combination. Filters and approximate search interact badly, and the failure is silent: the query returns fewer or worse results, with no error. Multi-tenant products have a sharper version of the same problem: a filter that is forgotten or applied in the wrong place leaks one customer's data to another.

## Concept

### What a vector database stores

A **record**: an ID, one or more vectors, and a payload of metadata (tenant, language, date, type, permissions, the source text). Plus the configuration: dimension, distance metric, index type and parameters, and, which many teams forget, **the embedding model that produced the vectors**. Vectors from different models are not comparable; mixing them gives meaningless results with no error.

### Writes

- **Upsert**: insert, or replace the record with the same ID.
- **Delete**: usually a tombstone, a mark that the record is dead, with the space reclaimed later by **compaction**. Graph indexes in particular cannot cheaply remove a node.
- **Index maintenance**: new vectors must be added to the index (an IVF list, a graph); heavy churn degrades some indexes until they are rebuilt.

### Filtered search

Three ways to combine a filter with approximate search:

| Strategy | How | Failure |
|---|---|---|
| **Pre-filter** | Select matching records, then search them exactly | Slow when the filter matches millions |
| **Post-filter** | Search approximately for k (or k × overfetch) results, then drop non-matching ones | Returns fewer than k, or worse results, when the filter is selective |
| **Filter-aware** | Apply the filter inside the index search, and keep searching until k matches are found | Needs index support; can still miss true neighbours |

Databases choose among these with a **query planner** that estimates how many records match. Selective filter: pre-filter and search exactly, since the subset is small. Broad filter: approximate search with the filter applied inside it.

### Multi-tenancy

When many customers share one collection, every query must be restricted to the caller's tenant. Options: a tenant field with a mandatory filter, a partition or collection per tenant, or a separate database per tenant. The filter must be enforced by code that cannot forget it, not by convention in every caller.

## Build it from scratch

[vector_store.py](vector_store.py) is a small store around a NumPy array and an IVF index (lesson 7.5): records with metadata, upserts as tombstone plus append, deletes, compaction, persistence that records the embedding model, and the filter strategies above.

```bash
uv run python tracks/07-search-and-retrieval/lessons/06-vector-databases/vector_store.py
```

Loading a store built with a different model is refused:

```python
if records["model"] != expected_model:
    raise ValueError(f"store was built with {records['model']!r}, not {expected_model!r}: "
                     "vectors from different models cannot be compared; re-embed")
```

### Filters against approximate search

The benchmark's 810 documents with metadata (product, device kind, page type), indexed with IVF (32 lists, 4 probed for approximate strategies). Each test query asks for 10 results under a filter. "Recall" is the share of the true top 10 matching documents that came back.

```
filter                 strategy          results returned  recall of true top 10
articles only          pre                           10.0                  1.000
articles only          post, fetch 10                 7.3                  0.724
articles only          post, fetch 100               10.0                  0.949
articles only          index                         10.0                  0.949
articles only          adaptive                      10.0                  0.949
one kind of device     pre                           10.0                  1.000
one kind of device     post, fetch 10                 0.7                  0.066
one kind of device     post, fetch 100                7.1                  0.598
one kind of device     index                          7.3                  0.602
one kind of device     adaptive                      10.0                  0.713
one product            pre                           10.0                  1.000
one product            post, fetch 10                 1.1                  0.106
one product            post, fetch 100                2.3                  0.234
one product            index                          2.3                  0.235
one product            adaptive                      10.0                  1.000
```

Read it by filter:

- **A broad filter** (articles, three quarters of the collection): post-filtering returns 7.3 of 10 results; fetching ten times as many fixes it.
- **A selective filter** (one kind of device, an eighth of the collection): post-filtering returns **0.7 results** on average for a request of 10. Overfetching by 10 helps but still returns 7. The query "succeeds" and the user sees almost nothing.
- **A very selective filter** (one product, ten documents): no post-filter setting recovers. Filtering inside the probed lists ("index") does no better, because the matching documents are mostly in lists that were never probed.
- **Adaptive probing** (keep probing lists until k matches are found, which pgvector calls an iterative scan) always returns 10. For one product it reaches every matching document and is exact. For a kind of device it stops as soon as it has 10 matches, which are not always the best 10: recall 0.713.
- **Pre-filtering** is always exact. For the one-product filter it is also the cheapest, because it searches ten vectors.

The solutions add the planner that real databases use: count the matches (a database estimates them from statistics), search the subset exactly when it is small, and use adaptive approximate search otherwise.

### Writes and compaction

```
after one delete and one insert: 810 live records, 811 stored rows
after compaction: 810 live records, 810 stored rows
```

### Tenant isolation

`TenantStore` in the solutions makes the tenant filter impossible to omit: callers pass a tenant, never a filter. It checks the results a second time, so that a bug in the index cannot leak another tenant's records. The test runs every tenant and asserts that only that tenant's records and shared pages come back.

## In production

The same ideas in real systems (both are in `vector_store.py` as reference):

**pgvector**, vectors in Postgres, often the right first choice when you already run Postgres:

```sql
CREATE TABLE articles (id text PRIMARY KEY, tenant text NOT NULL, kind text, body text,
                       embedding vector(128) NOT NULL, model text NOT NULL);
CREATE INDEX ON articles USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 200);
SET hnsw.iterative_scan = relaxed_order;   -- keep scanning when a filter removes candidates
SELECT id FROM articles WHERE tenant = $2 AND kind = 'watch' ORDER BY embedding <=> $1 LIMIT 10;
```

**Qdrant** (and Weaviate, Milvus, Pinecone): dedicated vector databases with payload indexes that make filters part of the graph search.

How to choose:

| Situation | Reasonable choice |
|---|---|
| Already on Postgres, up to tens of millions of vectors | pgvector |
| Need keyword and vector search together, already on Elasticsearch or OpenSearch | Their vector fields |
| Very large scale, heavy filtering, many tenants | A dedicated vector database |
| A prototype or a few hundred thousand vectors | A library (FAISS) or exact search in memory |

Other practice:

- **Store the model name and version** with the collection, and plan re-embedding as a migration: build a new collection, switch an alias.
- **Index the payload fields you filter on.**
- **Test filtered queries specifically**, with selective filters, and alert on queries that return fewer results than requested.
- **Enforce tenancy in one place**, ideally with a collection or partition per tenant when the number of tenants is modest.
- **Back up and monitor** like any database: replication, snapshots, index build times, memory.

## Pitfalls

- **Post-filtering with selective filters** and returning almost nothing, silently.
- **A tenant filter left to each caller.**
- **Mixing vectors from two embedding models.**
- **Forgetting compaction** until deleted records waste most of the memory.
- **Unindexed payload fields** used in filters.
- **Choosing a database by benchmark marketing** instead of measuring your own filtered queries.

## Exercises

See [exercises.md](exercises.md). Solutions: [vector_store_solutions.py](vector_store_solutions.py).

## Quiz

1. What does a vector database add to a vector index?
2. Why does post-filtering fail with selective filters?
3. What does adaptive (iterative) probing guarantee, and what does it not?
4. Why record the embedding model with the collection?
5. Why is a delete usually a tombstone?
6. How would you make it impossible for one tenant to see another's documents?

<details>
<summary>Answers</summary>

1. Records with metadata, filters, inserts, updates and deletes, persistence, replication, access control, and query planning around the index.
2. The approximate search returns the nearest vectors regardless of the filter; when few records match, few or none of those candidates pass.
3. It returns k matching results if they exist; it does not guarantee they are the true top k.
4. Vectors from different models cannot be compared; the store must refuse queries or data from another model.
5. Removing a record from an index structure, especially a graph, is expensive; marking it dead is cheap, and compaction reclaims space later.
6. Scope every search to a tenant in one wrapper or a separate partition, never by a filter each caller must remember, and verify results.

</details>

## Interview questions

1. **Users of a multi-tenant RAG product sometimes get very few results. What is happening?** Post-filtering after approximate search with a selective tenant filter; use filter-aware search, iterative scans, or per-tenant partitions.
2. **pgvector or a dedicated vector database?** pgvector when you already run Postgres and the scale and filtering fit; a dedicated database for very large scale, heavy filtering or many tenants; measure your workload.
3. **How do you change embedding models in production?** Re-embed into a new collection with the new model name, evaluate, switch traffic with an alias, keep the old collection until verified.
4. **How do vector databases handle deletes?** Tombstones excluded at query time, then compaction or index rebuilds.
5. **How would you test filtered vector search?** Compare filtered approximate results with exact filtered search on representative queries at several selectivities, and alert on short result lists.
6. **Design tenant isolation for vector search.** Partition or collection per tenant where feasible; otherwise a mandatory tenant filter enforced in one access layer, payload index on tenant, and result verification.
