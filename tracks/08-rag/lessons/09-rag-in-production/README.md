# 8.9 RAG in production

**Time:** about 3 hours. **Prerequisites:** 8.1 to 8.8. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Keep an index fresh incrementally, re-embedding only what changed
- Enforce access control at retrieval time, and explain why filtering afterwards is wrong
- Build a semantic cache that does not serve one product's answer for another
- Invalidate cached answers when their sources change
- Estimate cost and latency per answer and per month, and decide where to spend them

## Why it matters

A RAG demo answers questions about a fixed folder of documents for one user. A production system serves documents that change daily to thousands of users with different permissions, under a cost and latency budget. Each of those adds a way to be wrong that no demo shows: an answer from last month's policy, a confidential paragraph shown to a customer, a cached answer about the wrong product, a bill ten times the estimate.

## Concept

| Concern | Failure | Practice |
|---|---|---|
| **Freshness** | Answers from outdated documents | Incremental sync by content hash; update and delete; date metadata; freshness monitoring |
| **Access control** | Users see text they may not read | Filter *before* retrieval (index partitions or metadata filters); permissions synced from the source |
| **Caching** | Stale or wrong cached answers | Exact and semantic caches keyed on meaning *and* entities; invalidation from sources; TTLs |
| **Cost** | Tokens per answer times volume | Fewer, better passages; caching; smaller models for easy steps; prompt caching |
| **Latency** | Slow first token | Retrieval is milliseconds; the model is seconds; stream; cut steps |
| **Reliability** | Provider outages, slow dependencies | Timeouts, retries, fallbacks (lesson 6.9, Track 13) |

## Build it from scratch

[production.py](production.py):

```bash
uv run python tracks/08-rag/lessons/09-rag-in-production/production.py
```

### 1. Freshness

`IncrementalIndex` stores a hash of each chunk's content with its vector. A sync re-embeds only chunks whose hash changed, adds new ones and deletes removed ones:

```
   first sync:  {'embedded': 210, 'removed': 0, 'unchanged': 0}
   no changes:  {'embedded': 0, 'removed': 0, 'unchanged': 210}
   3 warranties edited: {'embedded': 3, 'removed': 0, 'unchanged': 207}
   one guide retired:   {'embedded': 0, 'removed': 7, 'unchanged': 203}
   texts embedded in total: 213 (four full rebuilds would have embedded 840)
   'what warranty does the Atlas tablet come with' -> 'The warranty of the Atlas tablet is 36 months. [1]' (now 36 months)
   'what warranty does the Atlas watch come with' -> 'The warranty of the Atlas watch is 6 months. [1]' (now 6 months)
```

At scale, re-embedding millions of chunks costs hours and money; syncing changes costs seconds. Deletion matters as much as update: a retired guide that stays in the index keeps answering.

### 2. Access control

The camera guides are staff-only (an unreleased product line):

```
   no filter: a public user's context contains staff-only text for 31 of 100 questions
   filter after retrieval (top 5, then drop): 31 questions get fewer than 5 passages (as few as 0)
   filter before retrieval (a separate public index): 168 of 210 chunks searchable, 0 leaks, always 5 passages
   staff  asks 'which is heavier, the Pulse camera or the Atlas watch': 'The Atlas watch is heavier. [1]'
   public asks 'which is heavier, the Pulse camera or the Atlas watch': "I don't know: the sources do not contain the answer."
```

Without a filter, staff-only text reaches the model's context for 31 public questions, and anything in the context can end up in the answer: telling the model "do not reveal" is not access control. Filtering the top 5 afterwards prevents the leak but starves the answer, down to zero passages (the same effect as post-filtering in lesson 7.6). Filter before retrieval: a metadata filter inside the vector search, or a separate index per audience.

### 3. A semantic cache

A semantic cache serves a stored answer when a new question's embedding is close enough to a stored question's. Each of the 66 cached questions gets a paraphrase, which should be served, and a near-miss: the same question about another product of the same kind, which must not get the first product's answer.

```
   e.g. 'how long does the battery of the Umbra tablet last' / 'what is the battery life of the Umbra tablet' / 'how long does the battery of the Atlas tablet last'
   cache            threshold  paraphrases served  near-misses served a wrong answer
   embedding only        0.95                0.20                               0.00
   embedding only        0.90                0.50                               0.02
   embedding only        0.80                0.76                               0.14
   embedding only        0.70                0.85                               0.42
   entity-keyed          0.95                0.20                               0.00
   entity-keyed          0.90                0.50                               0.00
   entity-keyed          0.80                0.76                               0.00
   entity-keyed          0.70                0.85                               0.00
```

With embeddings alone, every threshold that serves most paraphrases also serves wrong answers: "the battery of the Umbra tablet" and "the battery of the Atlas tablet" differ by one word and embed close together. At 0.70 the cache answers 42% of near-misses with another product's figure. Requiring the cached question's product and attribute to match removes every wrong answer at no cost in hits. The general lesson: similarity is not identity, so key caches on the entities that change the answer (product, customer, date, language).

From the solutions, a cache that remembers which documents each answer used, and drops those answers when the documents change:

```
cache without invalidation:
  before the update: The warranty of the Atlas tablet is 12 months. [1]
  after the update:  The warranty of the Atlas tablet is 12 months. [1]  (from cache)
source-aware cache:
  before the update: The warranty of the Atlas tablet is 12 months. [1]
  invalidated 1 cached answer(s) from ['atlas-tablet']
  after the update:  The warranty of the Atlas tablet is 48 months. [1]
```

A fresh index behind a stale cache still gives stale answers.

### 4. Cost and latency

Retrieval time is measured; the price ($3 per million input tokens, $15 per million output tokens) is an assumption for a mid-sized model:

```
     k       retrieval ms  tokens in  $ per answer  $ per 1M answers  correct
     3     0.34 (p95 0.39)        206       0.00122             1,217     0.96
     5     0.34 (p95 0.38)        288       0.00146             1,463     0.99
    10     0.35 (p95 0.39)        502       0.00211             2,107     0.99
    20     0.34 (p95 0.38)        936       0.00341             3,409     0.99
```

- **Retrieval takes a third of a millisecond** on 210 chunks, and tens of milliseconds on millions with an ANN index (lesson 7.5). A model's first token takes hundreds of milliseconds to seconds. Latency work belongs in the model step: fewer calls, shorter prompts, streaming, smaller models for easy steps.
- **k is a cost dial.** Beyond k=5, more passages cost 2.3 times as much for no accuracy here. Choose k from the evaluation, not by habit.
- From the solutions: 10,000 questions a day at k=5 costs about $438 a month at the assumed price; a 30% cache hit rate brings it to $307. An agent (lesson 8.8) at 2.4 model calls per question costs roughly 2.4 times as much: route easy questions around it.

## In production

- **Sync pipelines**: change feeds or scheduled crawls; content hashes; deletes propagated; ingestion versioned (lesson 8.2); a "last indexed" timestamp per source monitored for staleness.
- **Permissions**: copy access control lists from the source system into chunk metadata at ingestion, filter inside the vector database's query, and test with users of each role. Re-sync permissions when they change, not only content.
- **Multi-tenancy**: a separate index or namespace per tenant is the simplest guarantee against cross-tenant leaks.
- **Caching layers**: exact-match cache on normalized questions, semantic cache with entity keys and a high threshold, provider prompt caching for long fixed prefixes (lesson 6.8); TTLs and source-based invalidation.
- **Budgets**: cost per answer and per tenant, p95 latency per stage, alarms on both (Track 14); degrade gracefully (smaller k, smaller model) under load.
- **Logs**: question, rewritten query, chunk ids with versions, prompt, answer, latency and cost per stage, kept with privacy rules in mind (Track 15).

## Pitfalls

- **Full rebuilds as the only update path**, and deletes never propagated.
- **Access control in the prompt** ("do not reveal...") or after retrieval.
- **Semantic caches keyed on embeddings alone.**
- **Caches that outlive their sources.**
- **Optimising retrieval latency** while the model takes 99% of the time.
- **k chosen by habit**, paying for passages that change nothing.

## Exercises

See [exercises.md](exercises.md). Solutions: [production_solutions.py](production_solutions.py).

## Quiz

1. How does content hashing make re-indexing cheap, and what else must a sync handle?
2. Why is filtering after retrieval not enough for access control, and why is a prompt instruction worse?
3. Why did the embedding-only cache serve wrong answers, and what fixed it?
4. Why does a fresh index not guarantee fresh answers?
5. Where does the time go in a RAG answer?
6. What did raising k from 5 to 20 buy and cost?

<details>
<summary>Answers</summary>

1. Only chunks whose hash changed are re-embedded; a sync must also add new chunks and delete removed ones.
2. Filtering afterwards starves answers (down to zero passages) and is easy to get wrong; a prompt instruction leaves restricted text in the context, where it can appear in the answer.
3. Near-miss questions about another product embed almost identically; requiring the same product and attribute (entity keys) removed every wrong answer.
4. A cache can still serve answers built from old documents; invalidate cached answers whose sources changed.
5. Almost all in the model: retrieval takes milliseconds, generation hundreds of milliseconds to seconds.
6. Nothing in accuracy here; 3.2 times the input tokens and 2.3 times the cost per answer.

</details>

## Interview questions

1. **How do you keep a RAG index up to date?** Incremental sync by content hash with updates and deletes, change feeds, versioned ingestion, staleness monitoring, cache invalidation.
2. **How do you implement document-level permissions in RAG?** Sync ACLs into chunk metadata, filter inside the retrieval query (or partition indexes per tenant), never rely on the prompt, test per role.
3. **Would you add a semantic cache? What can go wrong?** Yes for repetitive traffic, with entity keys, a high threshold and source invalidation; the risk is serving a similar question's different answer, or a stale one.
4. **How would you cut the cost of a RAG system by half?** Measure first; reduce k and prompt size, cache, route easy questions to cheaper paths and models, use prompt caching.
5. **Your RAG endpoint's p95 latency is 6 seconds. Where do you look?** Per-stage traces: number of model calls (agents, rewrites), prompt length, output length, provider latency; stream the answer; retrieval is rarely the cause.
6. **How do you handle multi-tenant RAG?** A separate index or namespace per tenant, tenant-scoped caches, per-tenant budgets and monitoring.
