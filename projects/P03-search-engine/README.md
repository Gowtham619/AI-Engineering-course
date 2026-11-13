# P03 Autocomplete and inverted-index engine

**Track:** 2. **Time:** 10-12 hours. **Prerequisites:** lessons 2.5, 2.6, 2.9.

## What you build

A small search engine with two features: ranked keyword search and query autocomplete. It indexes 100,000 documents and answers both kinds of request in a few milliseconds.

```python
engine = SearchEngine(stop_words=most_common_terms(documents, 25))
engine.add_all(documents)

engine.search("vector search", k=3)   # [(doc_id, score), ...] best first
engine.suggest("vector se")           # ["vector search", "vector semantic", ...]
```

This is the project where the track's data structures stop being exercises. An inverted index decides which documents to look at, binary search intersects posting lists, a heap keeps the best results, and a trie drives autocomplete. It is also the keyword half of every hybrid RAG system you will build later; project P10 extends it into a full BM25 engine with an HTTP API.

## The corpus

`aicourse.corpus.generate_corpus(n)` returns `n` short documents of made-up words whose frequencies follow Zipf's law, as real text does: a handful of words are extremely common and most are rare. It is generated from a seed, so it needs no download and is identical on every run.

```python
from aicourse.corpus import generate_corpus
documents = generate_corpus(100_000)
```

The skew matters for performance. A word in the top 25 appears in a large share of all documents, so its posting list is enormous and tells you almost nothing. That is why search engines treat such words as stop words.

## Requirements

1. **Index** documents one at a time with `add`, assigning increasing IDs.
2. **Search with AND semantics.** A result must contain every query term. Ignore case, punctuation, stop words and repeated query terms.
3. **Rank with BM25**, best first, breaking ties by lower document ID. Lesson 7.2 gives the formula; read ahead, or start with term frequency × inverse document frequency and upgrade.
4. **Return only the top k**, without sorting every match.
5. **Suggest completions** for the last word being typed, most frequent first, keeping the earlier words: `"vector se"` gives `"vector search"`. Stop words are never suggested.
6. **Be fast.** On the 100,000-document corpus, search has a 95th-percentile latency under 10 ms and suggestions under 1 ms.
7. **Benchmark honestly.** Report build time, and median, 95th percentile and maximum latency over a few hundred queries that include one-word, two-word and three-word queries.
8. **Be correct.** Test against an independent brute-force implementation on a small generated corpus: same documents, same order, same scores.

## Getting started

Copy [starter/p03_search_starter.py](starter/p03_search_starter.py) into your repository as `p03_search.py`.

Suggested order:

1. Get a correct but slow engine working first: for each query, score every document. Write its tests. This becomes your brute-force reference.
2. Add the inverted index so only documents containing the query terms are touched.
3. Add ranking, then top-k with a heap.
4. Run the benchmark. Find the slowest queries and work out why. Common words? Many terms?
5. Optimize the intersection: start from the rarest term, and avoid walking the long lists.
6. Add the trie and `suggest`. Then make `suggest` fast enough that its cost does not depend on how many words share the prefix.

Design questions to answer in your README:

- What do you store for each (term, document) pair, and why?
- Which posting list do you iterate over, and how do you check the others?
- Where does the time go for a one-word query on a common term?
- What did precomputing suggestions cost you?

## Done when

- Search and suggest meet the latency targets on 100,000 documents, measured by your benchmark.
- Results match a brute-force implementation on a small corpus.
- Tests cover AND semantics, ranking order, ties, stop words, unknown terms and empty queries.
- Your README reports your benchmark numbers and answers the design questions.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Correctness | All requirements; matches brute force | Scores match to floating-point tolerance |
| Search speed | 95th percentile under 10 ms | Under 2 ms, with the reason explained |
| Suggest speed | Under 1 ms | Independent of how many words share the prefix |
| Data structures | Inverted index, heap and trie used appropriately | Each choice justified against an alternative you measured |
| Benchmark | Median and 95th percentile over a mixed query set | Also reports memory, and the slowest query with an explanation |
| Tests | Unit tests plus a brute-force comparison | A property-style test over many generated queries |

## Stretch goals

- **Phrase queries.** Store positions and support `"exact phrase"` matching, as in lesson 2.9.
- **OR queries with early termination.** Return the best k documents that match *any* term, without scoring every match.
- **Typo tolerance.** If a term is not in the vocabulary, find vocabulary terms within edit distance 1 (lesson 2.8) and search for those.
- **Deletion.** Support removing a document. What happens to the sorted posting lists and the statistics?
- **Persistence.** Save the index to disk and load it without re-reading the documents.
- **Real text.** Index a real collection, such as a dump of documentation pages, and compare its term-frequency curve with the synthetic corpus.

## Reference solution

[solution/p03_search.py](solution/p03_search.py), tested by [solution/test_p03_search.py](solution/test_p03_search.py). Open it after yours meets the bar.

Its benchmark on the author's laptop, for 100,000 documents and 300 mixed queries:

| | Median | 95th percentile | Maximum |
|---|---|---|---|
| Search | 0.07 ms | 0.8 ms | 4.3 ms |
| Suggest | 0.001 ms | | 0.009 ms |

Building the index takes about 0.8 seconds. Your numbers will differ; the ratios between them are what to compare. The slowest searches are one-word queries on common terms, where every matching document has to be scored. Multi-word queries are faster, because the engine walks only the rarest term's posting list and uses binary search to check the others.
