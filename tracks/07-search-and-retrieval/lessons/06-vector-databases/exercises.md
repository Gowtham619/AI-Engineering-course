# Exercises: 7.6 Vector databases

Solutions are in [vector_store_solutions.py](vector_store_solutions.py).

## 0. By hand

A collection of 1,000,000 records. An approximate index returns the 100 nearest candidates, then a filter that matches 1% of records is applied.

1. Assuming matches are spread evenly, how many of the 100 candidates are expected to pass the filter?
2. How large an overfetch is needed to expect 10 results?
3. With pre-filtering, how many vectors does an exact search over the filtered subset compare? Is that expensive?

<details>
<summary>Answers</summary>

1. 1.
2. About 1,000 candidates, ten times the original request, and more in practice because matches are rarely spread evenly.
3. 10,000 vectors: one small matrix product, a fraction of a millisecond. For selective filters, exact search over the subset is both correct and cheap.

</details>

## 1. A planner

Write `planned_search(store, query, k, where, exact_below)`: search the filtered subset exactly when it is small, otherwise use adaptive approximate search. Measure time per query and recall for the lesson's three filters.

## 2. Tenant isolation

Write `TenantStore`, which scopes every search to one tenant without letting the caller pass a filter. Write a test that tries every tenant and asserts no record of another tenant is ever returned.

## 3. Churn

Upsert 30% of the records with slightly changed vectors, without rebuilding the IVF centroids. Measure recall against exact search before and after, and after `compact()`. What would you monitor in production?

<details>
<summary>Answer</summary>

New rows are assigned to the nearest existing centroid, so recall stays close while the data's distribution is similar; if new data drifts, lists become unbalanced and recall at a fixed `nprobe` falls. Monitor tombstone share, list-size balance and recall on a fixed probe set, and rebuild when they drift.

</details>

## 4. Several vectors per record

Change the store to hold two vectors per record (one for the title, one for the body) and score a record by the maximum of its two similarities. Does it change nDCG@10 on the benchmark?

## 5. Stretch: pgvector

With the user's agreement to running Postgres with the pgvector extension (for example in Docker), load the benchmark with the course embedder's vectors, create an HNSW index, and run the lesson's three filters with and without `hnsw.iterative_scan`. Compare results returned and recall with this lesson's table.
