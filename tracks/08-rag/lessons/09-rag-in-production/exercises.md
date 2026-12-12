# Exercises: 8.9 RAG in production

Solutions are in [production_solutions.py](production_solutions.py).

## 0. By hand

1. An index has 2 million chunks. Each night 0.5% change and 0.1% are deleted. Embedding costs $0.02 per million tokens and chunks average 300 tokens. What does a nightly full rebuild cost, and what does an incremental sync cost?
2. A semantic cache has a 25% hit rate. Answers cost $0.004. What does the cache save on 50,000 questions a day over 30 days?
3. A public user asks a question; top-5 retrieval returns 3 staff-only chunks. With filtering after retrieval, how many passages reach the model? With filtering before retrieval?

<details>
<summary>Answers</summary>

1. Full rebuild: 2,000,000 × 300 = 600 million tokens, $12 a night. Incremental: 0.5% = 10,000 chunks, 3 million tokens, $0.06, plus 2,000 deletes (no embedding cost). Cheap either way at this price; the bigger cost of rebuilds is time and load.
2. 50,000 × 30 × 0.25 × $0.004 = $1,500 a month.
3. Two after; five before, all public.

</details>

## 1. Source-aware cache invalidation

Write `SourceAwareCache` that stores the documents each answer used and `invalidate(changed_docs)`. Show a stale answer without it and a fresh one with it.

## 2. A monthly budget

Write `monthly_cost(questions_per_day, cost_per_answer, cache_hit_rate)`. Add the agent from lesson 8.8 at 2.4 model calls per question, with 30% of questions routed to it. What is the monthly cost?

## 3. Permissions that change

A user loses access to the camera guides. Which caches and indexes must change, and how fast? Implement a cache keyed by audience and test that the user cannot receive a cached camera answer after losing access.

## 4. Freshness monitoring

Add an `indexed_at` timestamp per chunk and a report of the oldest chunk per source. Simulate a broken sync for one source and show the alarm you would set.

## 5. A latency budget

Write a function that takes per-stage latencies (rewrite, retrieval, rerank, generation) and a p95 target and reports which stage to cut first. Apply it to the single-shot and agentic pipelines with the assumed model speed.

## 6. Stretch: prompt caching

With the user's agreement to a few cents of cost, measure with the Claude API how prompt caching (lesson 6.8) changes cost and time to first token when the same long system prompt and instructions precede every question.
