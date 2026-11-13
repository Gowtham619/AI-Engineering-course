# Exercises: 2.10 Approximate nearest neighbour structures

Solutions are in [ann_structures_solutions.py](ann_structures_solutions.py). Generate data and queries together with `make_clustered_data` and hold the last rows out as queries, as the lesson's `main` does.

## 1. The recall-cost curve for IVF

Write `ivf_sweep(data, queries, n_lists, nprobes)` that builds one `IVFIndex` and returns `(nprobe, recall, fraction scanned)` for each value of `nprobe`. Print the table for 5,000 vectors, 64 lists and `nprobe` of 1, 2, 4, 8, 16, 64. Where does recall stop improving? What does the last row tell you?

## 2. Choose a setting

Write `cheapest_setting(sweep, target_recall)` that takes a sweep from exercise 1 and returns the setting that reaches the target recall while scanning the least, or `None` if none does. This is how an index is tuned in practice: fix the recall the product needs, then minimize cost.

## 3. The curve for the graph

Write `nsw_sweep(data, queries, efs)` returning `(ef, recall, fraction scanned)` for each search width. Compare the curve with IVF's on the same data: at a recall of 0.95, which index scans less?

## 4. Filtered search

Real queries often carry a condition: only documents the user may see. Write `filtered_search(index, query, k, allowed, nprobe)` that returns the `k` nearest neighbours whose IDs are in the `allowed` set. Use post-filtering: ask the index for more results than you need, drop the disallowed ones, and widen the request until you have `k` or have asked for everything.

Now suppose only 1 document in 1,000 is allowed. What happens to the cost, and what would you do instead?

<details>
<summary>Answer</summary>

You must fetch thousands of candidates to find ten allowed ones, so the index does almost no useful pruning. When a filter is that selective, it is cheaper to take the allowed IDs and run exact search over just those. Vector databases switch between these strategies based on an estimate of the filter's selectivity.

</details>

## 5. Break the graph

In `NSWIndex._select`, replace the selection rule with "take the `limit` nearest candidates", rebuild, and measure recall on clustered data at `ef = 50`. Then measure both versions on data with a single cluster. Explain the difference.

<details>
<summary>Answer</summary>

On clustered data, nearest-only links stay inside each cluster and recall drops sharply, because a search cannot cross between clusters. With a single cluster there are no islands to get stuck on, and the two versions behave similarly. Diverse links matter when the data has structure, which real embeddings do.

</details>

## 6. LSH parameters

Measure recall and fraction scanned for `LSHIndex` with 1, 4, 8 and 16 tables at 10 bits, then with 8 tables at 6, 10 and 14 bits. Describe the effect of each parameter in one sentence each.

## 7. Stretch: add the hierarchy

Turn `NSWIndex` into a two-layer index: put a random 5% of the nodes in an upper layer with its own links, search that layer greedily to find a good entry point, then run the normal search on the bottom layer from there. Does a better entry point reduce the fraction scanned at equal recall?
