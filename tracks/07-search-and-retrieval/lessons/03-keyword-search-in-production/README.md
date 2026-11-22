# 7.3 Keyword search in production

**Time:** about 3 hours. **Prerequisites:** 7.1, 7.2. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Build an analyzer pipeline and measure what each stage contributes
- Handle synonyms, identifiers, field weights and typos
- Translate those choices into Elasticsearch, OpenSearch and Postgres configuration
- Decide which keyword-search features are worth their cost

## Why it matters

Lesson 7.2 built BM25 on a tokenizer that lower-cases and splits on punctuation. Real keyword search spends most of its engineering on what happens before BM25: the **analyzer**, which decides what counts as the same word. "costs" and "cost", "LU-7064" and "lu 7064", "battery life" and "charge duration", "Lumen" and "Lmuen". Every one of those is a decision, and each can help one kind of query and hurt another.

Keyword search is also far from obsolete. It is fast, cheap, explainable, needs no model, handles identifiers and rare terms better than embeddings, and is half of every hybrid system (lesson 7.7). Most production search, including most RAG retrieval, still runs a keyword engine somewhere.

## Concept

### The analyzer pipeline

Text passes through stages, at index time for documents and at search time for queries:

1. **Tokenizer**: split into tokens. Choices: on whitespace and punctuation; keeping hyphenated codes, emails, URLs whole; for languages without spaces, a dictionary or n-gram tokenizer.
2. **Lowercasing**, and often accent folding (`café` to `cafe`).
3. **Stop words**: drop very common words. Saves index space, and loses meaning when the stop words matter ("The Who", "to be or not to be").
4. **Stemming** or **lemmatization**: reduce inflections to one form. Stemmers strip suffixes by rule (Porter, Snowball); lemmatizers use a dictionary. Both raise recall and occasionally merge words that should stay apart ("university" and "universe" under aggressive stemmers).
5. **Synonyms**: rules mapping alternative phrasings together, at index time, query time, or both.

The rule that matters most: **documents and queries must be analyzed compatibly.** If the index stems and the query does not, nothing matches.

### Fields

A document has parts: title, body, tags, product code. A match in the title usually means more than one in the body. Engines index fields separately and weight them at query time (`title^2`). Identifiers belong in an exact-match field of their own.

### Typos

Two common approaches:

- **Character n-grams**: index overlapping pieces of words, so a misspelling still shares most pieces with the correct word. Works well on long words, poorly on short ones, and must live in its own field with a low weight, or it floods the ranking.
- **Edit distance**: rewrite an unknown query word to known words within one or two edits. This is Elasticsearch's `fuzziness`. Known words are never touched, so it cannot hurt correctly spelled queries.

## Build it from scratch

[analyzers.py](analyzers.py) builds each stage as a small function and combines them with `make_analyzer`. The shared BM25 (`src/aicourse/bm25.py`) takes any analyzer. The stemmer:

```python
for suffix, replacement in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ...):
    if word.endswith(suffix) and len(word) - len(suffix) >= 3:
        ...
```

maps "costs" to "cost", "connecting" and "connected" to "connect", and "batteries" to "battery". It leaves "glass" and "bus" alone; an early version turned "glass" into "glas", which a test caught. Writing a stemmer is mostly writing exceptions, which is why real systems use Snowball's.

### Adding one stage at a time

nDCG@10 on the 360 development queries:

```bash
uv run python tracks/07-search-and-retrieval/lessons/03-keyword-search-in-production/analyzers.py
```

```
analyzer                              all  keyword  paraphrase   code
lowercase + split                   0.401    0.712       0.098  0.393
+ stop words                        0.397    0.712       0.078  0.402
+ stemming                          0.401    0.712       0.080  0.411
+ whole codes                       0.419    0.712       0.079  0.467
+ synonyms                          0.528    0.729       0.196  0.659
+ character 3-grams, same field     0.446    0.712       0.170  0.456
+ character 3-grams, own field      0.478    0.728       0.170  0.535
```

- **Stop words** slightly *hurt* paraphrase queries. They removed words from phrasings such as "runtime on a charge", and shifted BM25's length normalization. Their main benefit, a smaller index, is irrelevant at this size.
- **Stemming** does almost nothing here, because this benchmark's text rarely inflects words. On real text it usually helps recall; measure it on yours.
- **Whole codes** add 0.07 on code queries: "lu-7064" as one term is far more specific than "lu" and "7064" separately.
- **Synonyms** are the largest gain by far: paraphrase queries double, and code queries improve because their topic phrasing is random. This is the vocabulary-mismatch problem, solved by hand. It works because someone wrote the rules. Lesson 7.4 learns them from data instead.
- **Character 3-grams in the same field** lose 0.08 overall: thousands of tiny piece matches drown the meaningful ones. In their own field with a low weight, they cost less.

### Synonyms: where to apply them

From the solutions:

```
  none                                   0.419
  query-time, expand to all phrasings    0.580
  index-time, expand to all phrasings    0.603
  both, map to one topic term            0.528
```

Expanding every phrasing into all its alternatives beat the main table's approach of adding a single topic term: more matching terms give BM25 more to work with. Index-time expansion was best, and has a cost: changing a synonym means re-indexing everything. Query-time expansion can change without re-indexing. Many teams use query-time synonyms for that reason.

### Field weights

```
  None                             0.528
  {'title': 1.0, 'body': 1.0}      0.537
  {'title': 3.0, 'body': 1.0}      0.524
```

Separate fields help a little; tripling the title's weight helps nothing here, because every article's title repeats words from its first sentence. Weights are a parameter to tune on development queries, not a rule.

### Typos

The product name in each query misspelled by swapping two letters ("Vela" to "Vlea"):

```
  words only             clean 0.462, misspelled 0.325
  words + 3-gram field   clean 0.460, misspelled 0.343
  edit-distance rewrite  clean 0.462, misspelled 0.452
```

Edit distance recovers almost everything and costs nothing on clean queries. The n-gram field recovers little: a swap inside a four-letter word changes three of its four 3-grams. Edit distance counts a swap of neighbouring letters as one edit:

```python
if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
    d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
```

The rewrite scans the whole vocabulary for each unknown word, which is fine for a few thousand terms. Engines use automata or tries (lesson 2.9) to do it in microseconds over millions.

## In production

The same choices, as configuration. **OpenSearch or Elasticsearch**: a custom analyzer for documents, a search analyzer with synonyms for queries, and a `keyword` field for codes:

```json
"analyzer": {
  "help_text":  {"tokenizer": "standard", "filter": ["lowercase", "stop", "porter_stem"]},
  "help_query": {"tokenizer": "standard", "filter": ["lowercase", "stop", "product_synonyms", "porter_stem"]}
},
"properties": {"title": {"type": "text", "analyzer": "help_text", "search_analyzer": "help_query"},
               "code":  {"type": "keyword"}}
```

queried with `multi_match` over `["title^2", "body"]` and `"fuzziness": "AUTO"`. **Postgres** full-text search, often enough for a few million documents:

```sql
ALTER TABLE articles ADD COLUMN search tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', title), 'A') || setweight(to_tsvector('english', body), 'B')) STORED;
CREATE INDEX articles_search ON articles USING GIN (search);
SELECT id, ts_rank_cd(search, query) FROM articles, websearch_to_tsquery('english', '...') query
WHERE search @@ query ORDER BY 2 DESC LIMIT 10;
```

Note that Postgres's built-in ranking is not BM25; extensions such as ParadeDB add BM25. All of this is in `analyzers.py` as reference configuration.

Other practice:

- **Changing an analyzer means re-indexing.** Plan for it: index into a new index and switch an alias.
- **Use the engine's analyze API** to see what a string becomes. Most "search is broken" bugs are analyzer bugs.
- **Keep synonym lists in version control** and evaluate every change.
- **Log zero-result queries.** They are the cheapest source of missing synonyms and typos.

## Pitfalls

- **Different analysis for documents and queries.**
- **Stop words that carry meaning** for your domain.
- **N-grams in the main field.**
- **Splitting identifiers** into meaningless pieces.
- **Synonym rules that are too broad**: "apple" the fruit and the company.
- **Tuning field weights by intuition.**
- **Forgetting to re-index** after an analyzer change, and comparing results from two different indexes.

## Exercises

See [exercises.md](exercises.md). Solutions: [analyzers_solutions.py](analyzers_solutions.py).

## Quiz

1. What does an analyzer do, and why must queries and documents use compatible ones?
2. Why did stop-word removal slightly hurt paraphrase queries here?
3. Why does a model code deserve its own term or field?
4. Where can synonyms be applied, and what is the operational trade-off?
5. Why did character 3-grams fail to fix "Vlea" while edit distance succeeded?
6. Why must n-grams go in a separate field?

<details>
<summary>Answers</summary>

1. It turns text into the terms that are indexed and matched; if the two sides produce different terms, matches are missed.
2. It removed words from multi-word phrasings and changed length normalization, while its usual benefit, index size, did not matter.
3. The whole code is rare and specific; its pieces are common and match unrelated documents.
4. At index time (re-index to change), query time (change freely), or both; query-time is easier to maintain.
5. A swap in a short word changes most of its 3-grams; edit distance counts a swap as a single edit.
6. Their many small matches outweigh the real word matches and degrade ranking.

</details>

## Interview questions

1. **Users search for product codes and get nothing. What do you check?** The tokenizer splitting the code, a missing exact-match field, and lowercasing or normalization differences between index and query.
2. **How would you add typo tolerance?** Edit-distance fuzzy matching on unknown terms, limited by word length, plus spelling suggestions from query logs; n-grams in a separate field for partial matching.
3. **Should synonyms be applied at index time or query time?** Query time for agility and no re-indexing; index time when query latency matters more; measure both.
4. **When is Postgres full-text search enough?** For moderate collections where operational simplicity beats advanced relevance features; add a BM25 extension or a dedicated engine when ranking quality or scale demands it.
5. **How do you choose field weights?** Tune on a judged development set, per field, and check per query type.
6. **Keyword search or embeddings for a new product search?** Both: keyword for exact terms, identifiers and explainability; embeddings for paraphrases; combine them (lesson 7.7).
