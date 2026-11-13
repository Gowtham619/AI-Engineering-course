# Exercises: 7.2 BM25 from scratch

Try each exercise before opening [bm25_solutions.py](bm25_solutions.py).

## 1. Explain a score

Write `explain(index, query, doc_id)` that returns a dictionary from each query term to its contribution to the document's score. The values must sum to `index.score(query, doc_id)`. Search engines expose exactly this for debugging rankings.

## 2. Delete documents

Subclass `BM25Index` and add `remove(doc_id)`. After removing a document, every score must be identical to an index that never contained it. Think about which statistics change, and avoid scanning every posting list to find the document's terms.

## 3. Feel the parameters

Using the three documents from the lesson and the query `cat`:

1. Predict, before running anything, which of d1 and d2 scores higher with `b = 0` and with `b = 1`.
2. Check your prediction in code.
3. Explain the result at `b = 1` using the formula.

<details>
<summary>Answer</summary>

With `b = 0` length is ignored, so d2 (two occurrences) wins clearly: 0.646 against 0.470. As `b` rises the gap closes; at the default 0.75 it is 0.567 against 0.524. At `b = 1` the two tie exactly at 0.544.

The tie is not a coincidence. With `b = 1` the term-frequency part is `tf / (tf + k1 · len / avg_len)`. d2 has twice the occurrences and twice the length of d1, so numerator and denominator both double. Full length normalization makes the score depend on the term's density in the document, not its raw count.

</details>

## 4. Measure it

Write `reciprocal_rank(results, relevant)` that returns `1 / rank` of the first relevant document ID in `results`, or 0 if none is relevant. Then write five queries for a small corpus of your own, label the relevant document for each, and compute the mean reciprocal rank of your index. Change `k1` and `b` and see whether it moves.

## 5. Stretch: stop words and stemming

Add an optional stop-word list and a crude stemmer (strip a trailing "s") to the tokenizer. Does d3 now match the query `cat`? Find one query where stemming makes results worse, and explain why.
