# P10 BM25 search engine

**Track:** 7. **Time:** 12-16 hours. **Prerequisites:** P03, lessons 7.1, 7.2, 7.3. **Needs:** nothing beyond the base install.

## What you build

A keyword search service: the engine behind a search box, or behind the keyword half of a RAG system.

```
$ python p10_engine.py serve --port 8010
serving 810 documents on http://127.0.0.1:8010

$ curl 'localhost:8010/search?q="battery+life"+nova&k=3'
{"query": "\"battery life\" nova", "results": [{"id": "d0550", "score": 12.518, "title": "Nova camera: battery life"},
 {"id": "d0600", "score": 9.737, "title": "About battery life"}, {"id": "d0250", "score": 9.2031, "title": "Juno earbuds: battery life"}]}

$ python p10_engine.py evaluate
engine ndcg@10         0.430
reference ndcg@10      0.420
```

P03 built an inverted index with ranked search and autocomplete. P10 turns it into something you could run: positions for phrase queries, the analyzer choices of lesson 7.3, updates and deletes, an index that survives a restart, an HTTP API, and a measured comparison with a reference implementation.

## Requirements

### Indexing

1. A **positional** inverted index: for each term, the documents containing it and the positions where it occurs.
2. An analyzer: lowercase, split, stop words removed *with original positions kept* (so a phrase with a stop word in it still matches correctly), light stemming, and whole model codes kept as their own terms.
3. **Updates and deletes**: adding an existing ID replaces the document; deleting removes it from every posting list.

### Search

4. **BM25** ranking, ties broken deterministically.
5. **Phrase queries**: quoted text must appear with its terms at consecutive positions. Unquoted terms still contribute to the score.
6. A query that matches nothing returns an empty list, not an error.

### Persistence and service

7. **Save and load** the index. Writes must be atomic: a crash mid-save never leaves a corrupt index.
8. An **HTTP API** with the standard library: `GET /search?q=&k=`, `GET /health`, `POST /documents` (JSON `id` and `text`), `DELETE /documents/<id>`. JSON responses, `400` for bad input, `404` for unknown paths. Thread-safe writes.

### Evaluation

9. An `evaluate` command that indexes `aicourse.searchdata`'s benchmark and reports nDCG@10 on the test queries for your engine and for the reference `aicourse.bm25`, also by query type.
10. **Your engine's nDCG@10 must be within 2 points of the reference.** Explain any difference.

### Tests

11. Offline, a few seconds: analysis and positions, phrase queries (including adjacency and stop-word gaps), whole codes, updates and deletes, persistence round trip, every API route and error code against a live server on a free port, and the evaluation bar.

## Getting started

Copy [starter/p10_engine_starter.py](starter/p10_engine_starter.py) into your repository as `p10_engine.py`.

Suggested order:

1. `analyze`, with tests on positions. Decide how stop words affect positions before writing phrase search.
2. Index and BM25 search. Check your scores against `aicourse.bm25` with a plain analyzer: they should be identical.
3. Phrase search. Test "battery life" against a document that has "life of a battery".
4. Updates, deletes and persistence.
5. The HTTP server. Test it by starting it on port 0 in a thread and calling it with `urllib`.
6. The evaluation, by query type.

Questions to answer in your README:

- Why must positions be kept for removed stop words?
- Where does your engine differ from the reference, and on which query types does that change nDCG?
- What happens to your phrase search for a query of one word? Of a phrase made only of stop words?
- How long does indexing the benchmark take, and how large is the saved index? What would you change for ten million documents?

## Done when

- nDCG@10 within 2 points of the reference, with the difference explained.
- Phrase queries behave correctly on hand-made cases.
- The server answers every route correctly in tests against a live instance.
- The index survives a save and load with identical results.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Index | Positional, with updates and deletes | Compact postings (delta-encoded positions); memory measured |
| Analysis | Stop words with positions, stemming, codes | Analyzer configurable and evaluated per stage |
| Ranking | BM25 matching the reference | `k1` and `b` tuned on development queries |
| Phrases | Correct adjacency | Proximity scoring for near-matches |
| Service | All routes, errors, thread-safe writes | Pagination, request logging, latency percentiles |
| Evaluation | Within 2 points, by type | A public benchmark (stretch) |

## Stretch goals

- **A public benchmark.** With the user's agreement to the download, index BEIR SciFact and compare your nDCG@10 with the published BM25 figure.
- **Query autocomplete** from P03, served at `/suggest`.
- **Highlighting**: return the matching passage with query terms marked, using the positions.
- **Proximity**: score documents higher when query terms appear close together, even without quotes.
- **Compression**: delta-encode positions and document IDs and measure the index size.

## Reference solution

[solution/p10_engine.py](solution/p10_engine.py), tested by [solution/test_p10_engine.py](solution/test_p10_engine.py). Open it after yours meets the bar.

```
engine ndcg@10         0.430
reference ndcg@10      0.420
engine keyword         0.704
engine paraphrase      0.098
engine code            0.489
```

The engine is one point above the reference. The difference comes from the analyzer. Whole model codes as terms lift code queries from 0.441 (reference) to 0.489. Stop-word removal costs a little on paraphrase queries (0.113 to 0.098), the same effect lesson 7.3 measured. No keyword engine fixes paraphrases; that is P11's job.
