# Exercises: 7.3 Keyword search in production

Solutions are in [analyzers_solutions.py](analyzers_solutions.py).

## 0. By hand

Run each string through: lowercase, split on non-alphanumerics, drop stop words, stem with this lesson's rules, keep whole codes.

1. "What does the LU-7064 cost?"
2. "Connecting the Nova earbuds"
3. "Is the battery lasting longer?"
4. What is the edit distance between "vela" and "vlea"? Between "orbit" and "orbits"? Between "atlas" and "alast"?

<details>
<summary>Answers</summary>

1. `["lu", "7064", "cost", "lu-7064"]`.
2. `["connect", "nova", "earbud"]`.
3. `["battery", "last", "longer"]` ("longer" has no listed suffix).
4. 1 (a swap), 1 (an insertion), 2 (two swaps: "atlas" to "altas" to "alast").

</details>

## 1. Where synonyms go

Write `synonym_placement(bench, queries)`: the same rules applied to documents only, to queries only, and to both. Explain why one-sided expansion has to expand a phrase into *all* its alternatives, while two-sided expansion can map them to one shared term.

<details>
<summary>Answer</summary>

A term only matches if it is on both sides. If only the query is expanded, it must contain every phrasing a document might use; if only documents are expanded, each must contain every phrasing a query might use. When both sides go through the same rules, mapping to one shared term is enough. Here full expansion scored 0.580 at query time and 0.603 at index time, against 0.528 for a single shared term: the extra matching terms helped BM25.

</details>

## 2. Stop words that matter

Write `empty_after_stopwords(queries)`. Which real queries in your own domain would break? What do engines do about it?

<details>
<summary>Answer</summary>

"The Who", "it", "how do i" disappear. Engines typically keep a version of each field without stop-word removal, or fall back to it when a query becomes empty or very short.

</details>

## 3. A better stemmer

List five words that this lesson's stemmer gets wrong (over-stemming or under-stemming). Compare with the Porter2 stemmer from the `snowballstemmer` package (with the user's agreement to the install). Does the better stemmer change nDCG on this benchmark? Why or why not?

## 4. Tune the fields

Grid-search the title and body weights on development queries, then check the best setting on test queries. How much of the development gain survives?

## 5. Fuzzy, carefully

`FuzzyQuery` rewrites any unknown word of four letters or more. Find a correctly spelled query word that it rewrites wrongly (a real word that is not in the index). What rule would prevent it?

## 6. Stretch: a real engine

With the user's agreement to the installation, run OpenSearch or Elasticsearch in Docker, create the index from `OPENSEARCH_INDEX`, load the benchmark's documents, and run the development queries with `multi_match`. Compare nDCG@10 with this lesson's best analyzer.
