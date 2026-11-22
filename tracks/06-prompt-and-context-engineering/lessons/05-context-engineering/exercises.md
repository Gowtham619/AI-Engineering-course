# Exercises: 6.5 Context engineering

Solutions are in [context_builder_solutions.py](context_builder_solutions.py).

## 0. By hand

1. A request has 4,000 tokens of tools and system prompt, 10,000 tokens of documents, and a 50-token question. The second request is identical except for the question. With reads at 0.1 and writes at 1.25 of the input price, what does each request cost relative to sending it uncached?
2. The same, but the system prompt starts with "Today is Tuesday." and the next request is on Wednesday.
3. Reorder these blocks for caching: `[user message, tools, conversation history, system prompt, documents]`.

<details>
<summary>Answers</summary>

1. First: everything is written, `1.25`. Second: 14,000 tokens read at 0.1 and 50 at full price: `(1,400 + 50) / 14,050 = 0.10`.
2. The prefix differs from the first character: the second request costs `1.25` again.
3. Tools, system prompt, documents, history, user message.

</details>

## 1. How many documents?

Write `recall_at_k(ks)`, returning for each k the share of questions whose answer article is in the top k, and the mean tokens. Choose a k for this corpus and justify it.

## 2. When caching pays

Write `break_even_reuses(write_price, read_price)`. Compare the 5-minute cache (write 1.25) and the 1-hour cache (write 2.0). When is the 1-hour cache worth its higher write price?

<details>
<summary>Answer</summary>

0.28 and 1.11 reuses. The 1-hour cache needs at least two requests to reuse the prefix, and is worth it when requests sharing a prefix arrive more than five minutes apart, such as a user who pauses between questions, so the 5-minute cache would have expired.

</details>

## 3. Divide the window

Write `allocate(window, fixed, output_reserve, shares)`. Use it for a 200,000-token window with a 3,000-token system prompt, 2,000 tokens of tools, a 16,000-token output reserve, and documents and history sharing the rest 60:40. Then make `trim_history` from lesson 6.1 respect the history budget.

## 4. A better ranker

Find the questions for which the answer article is not in the top 3. What do they have in common? Change the ranker (for example, weight title words more) and measure recall at 3 again.

<details>
<summary>Answer</summary>

All four are price questions ("How much does the Atlas router cost?"). The article says "costs" and its title says "price"; the ranker matches whole words, so "cost" matches neither, and the product name alone ties all five of that product's articles. Two fixes: reduce words to a common stem ("costs" to "cost"), or add synonyms to the query. Track 7 covers both, and the general fix for vocabulary mismatch: combining keyword search with embedding search.

</details>

## 5. Cache breakpoints

Extend `simulate_cache` with explicit breakpoints: only prefixes ending at a breakpoint are written to the cache. Compare one breakpoint after the documents with one after the documents plus one at the end of the history.

## 6. Stretch: verify on the real API

With the user's agreement to the cost, send two requests with the same 5,000-token system prompt and different questions to the Claude API with `cache_control`, and print `usage.cache_creation_input_tokens` and `usage.cache_read_input_tokens` for each. Then put a timestamp at the start of the system prompt and repeat.
