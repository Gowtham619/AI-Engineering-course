# 6.5 Context engineering

**Time:** about 3 hours. **Prerequisites:** 6.1, 6.4. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Decide what goes into the context window for each request: selection, packing, compression and ordering
- Measure a context strategy before any model sees it
- Lay out requests so that the prompt cache serves most of each one
- Divide a context window between its competing uses

## Why it matters

Prompt engineering is about the instructions. **Context engineering** is about everything else in the request: the documents, the conversation history, the tool definitions and results, the user's data. In real applications that is almost all of the tokens, and the main reason applications succeed or fail.

A model can only use what is in its window, and does not use everything there equally well (lesson 6.1). Too little context and it guesses. Too much and the answer is buried, cost and latency rise, and quality can fall. Every request is a decision about what to include, and that decision can be measured without calling a model at all.

## Concept

### What competes for the window

| Part | Changes | Typical size |
|---|---|---|
| System prompt | Rarely | Hundreds to thousands of tokens |
| Tool definitions | Rarely | Hundreds per tool |
| Retrieved documents | Every request | Thousands to hundreds of thousands |
| Conversation history | Grows every turn | Unbounded without trimming |
| Tool results | Every step of an agent loop | Unbounded without limits |
| The current request | Every request | Small |
| Reserved for the reply | — | Your `max_tokens` |

### Four operations

1. **Select.** Choose the pieces relevant to this request. For documents this is retrieval: ranking by relevance, the subject of Track 7.
2. **Pack.** Fit the selected pieces into a budget, in order of relevance, without cutting a piece in half.
3. **Compress.** Shrink what you keep: extract the relevant sentences, summarize older history, return only needed fields from tools.
4. **Order.** Put what matters where it is used most reliably: stable material first, the most relevant documents at the start and end of a document block rather than in the middle, and the question and instructions last.

### Measure the context, not only the answer

The first question about any context strategy is whether the information needed to answer is in the context at all. That can be measured directly: for a set of questions with known answer sources, how often does the built context contain the source, and at what size? If the answer is not in the window, no prompt will fix it. Measure this first, then model quality.

### Compression: extract before you summarize

**Extractive** compression keeps a document's own sentences and drops the rest. It cannot introduce an error. **Abstractive** compression, a model's summary, can shrink much more and can lose or distort details. Use extraction for facts; use summaries for long histories where the gist is enough, and keep exact values (IDs, amounts, dates) outside the summary.

### Prompt caching

Providers can cache the processed form of a prompt prefix and reuse it on later requests. A cached read costs a fraction of normal input and arrives faster. On the Claude API, a read costs about a tenth of the input price; writing a prefix into the cache costs a little more than normal input (1.25 times for the 5-minute cache, 2 times for the 1-hour cache).

The rule that governs everything: **caching is a prefix match.** A request reuses the cache only for the part that is byte-for-byte identical to an earlier request *from the start*. One changed character invalidates everything after it. So:

- **Stable first, volatile last.** Tools, then system prompt, then fixed documents, then history, then the new message.
- **Nothing that changes per request in the stable part.** A timestamp, a request ID or a user's name at the top of the system prompt disables caching entirely.
- **Deterministic serialization.** Tool lists in a fixed order; JSON with sorted keys.
- **Long enough to cache.** Prefixes below a minimum size (it varies by model) are not cached.
- **Verify it.** The response's usage reports cached tokens; if they are zero on repeated requests, something in the prefix is changing.

## Build it from scratch

[context_builder.py](context_builder.py) works on a generated help centre: 50 articles, five for each of ten products, each holding one fact among filler sentences, and one question per fact. Sending all of them costs 4,798 tokens.

```bash
uv run python tracks/06-prompt-and-context-engineering/lessons/05-context-engineering/context_builder.py
```

### Strategies, measured

A budget of 1,500 tokens. "Answer in context" is the share of the 50 questions whose answer article made it in; "answer share" is the fraction of the context that is the answering sentence.

```
strategy                      answer in context   tokens  answer share
everything                                 100%    4,798          0.3%
first that fit                              30%    1,419          0.3%
ranked, packed                             100%    1,446          1.0%
ranked, top 3                               92%      283          4.6%
ranked, top 3, compressed                   92%       96         13.6%
```

- **Everything** contains every answer, as 0.3% of the context. It works while the corpus fits, and stops working when it does not.
- **First that fit**, packing articles in whatever order they are stored, contains the answer 30% of the time. This is what naive truncation does.
- **Ranked, packed**: rank by relevance (a compact BM25), then pack. Every answer, at under a third of the tokens.
- **Top 3** is a sixth the size again, and misses 8%. Those are questions where the right article ranked fourth or lower: the ranker's mistakes, which Track 7 works on.
- **Compressed**: the same three articles cut to the sentences that share a word with the question or contain a number. Same recall, a third of the tokens, and the answer is now 14% of the context instead of 1%.

How many articles to keep is a trade-off you can read off a curve (from the solutions):

```
k  answer in top k  tokens
1              88%      95
2              90%     188
3              92%     283
5             100%     479
10            100%     955
```

Five articles reach every answer here in a tenth of the tokens of sending all 50. On a real corpus, draw this curve on your own questions and choose the knee.

### Ordering

`edges_first` reorders ranked documents as 1, 3, 5, 6, 4, 2: the strongest at both ends, the weakest in the middle, where models attend least reliably. It costs nothing and is worth doing whenever many documents go in.

### The prompt cache

`simulate_cache` applies the prefix rule to a sequence of requests: blocks in order, each served from cache only if it and everything before it match an earlier request. A 10-turn conversation with a long system prompt and 20 articles, and a timestamp that changes every request, placed in three positions:

```
  timestamp at the very top                     0% of input tokens cached, cost 1.25 of uncached
  timestamp after the documents                76% of input tokens cached, cost 0.38 of uncached
  timestamp in the newest message              88% of input tokens cached, cost 0.24 of uncached
```

- **At the top**, nothing can ever match. Worse than no caching: every request pays the cache-write premium.
- **After the documents**, the system prompt and documents are reused, but the growing history after the timestamp never is.
- **In the newest message**, everything before it, including the history, is reused.

The same content, the same model, five times cheaper on input, from where one line goes. Caching pays for itself quickly: at these prices, the write premium is recovered by a single reuse.

## In production

- **On the Claude API**, mark the end of the stable prefix with `cache_control` (or use automatic caching on the request), and check `usage.cache_read_input_tokens` on the second request.
- **Retrieval is the selection step** for documents (Track 7). Evaluate it with recall at k on your own questions before tuning prompts.
- **Bound every tool result** (lesson 6.4): fields, rows, characters.
- **Trim or summarize history** before the window fills (lesson 6.1). Some providers offer server-side compaction, and context editing that clears old tool results automatically.
- **Keep a budget per part**, so that one growing part (history, tool results) cannot crowd out the rest (exercise 3).
- **Long-context models still benefit from selection.** A million-token window lets you send everything; it does not make sending everything accurate or cheap.

## Pitfalls

- **Truncating in storage order** instead of by relevance.
- **Measuring only the final answer**, so retrieval failures look like model failures.
- **Anything per-request at the top of the prompt**: timestamps, IDs, user names.
- **Non-deterministic prefixes**: unordered tool lists, unsorted JSON.
- **Summarizing exact values.**
- **Unbounded tool results** in agent loops.
- **Assuming a bigger window removes the need to choose.**

## Exercises

See [exercises.md](exercises.md). Solutions: [context_builder_solutions.py](context_builder_solutions.py).

## Quiz

1. What is the first thing to measure about a context strategy?
2. Why can "first that fit" miss most answers while "ranked, packed" misses none, at the same size?
3. What is the difference between extractive and abstractive compression, and when is each safe?
4. Why does a timestamp at the top of the system prompt disable caching?
5. Where should per-request content go?
6. When does a cache write pay for itself?

<details>
<summary>Answers</summary>

1. Whether the context contains the information needed to answer, and at what size.
2. Both fill the budget, but only ranking chooses the relevant articles; storage order is unrelated to the question.
3. Extractive keeps original sentences and cannot add errors; abstractive rewrites and can. Extract for facts, summarize for gist.
4. Caching is a prefix match; a changing first line means no request ever shares a prefix with an earlier one.
5. At the end: in the newest message, after everything stable.
6. When the prefix is reused at least once (with a write premium of 1.25 and reads at 0.1 of the input price).

</details>

## Interview questions

1. **How do you decide what goes in the context for a RAG system?** Retrieve candidates, rank by relevance, pack to a token budget without splitting chunks, compress if needed, order with the best at the edges, and measure recall at the chosen budget.
2. **Your prompt cache hit rate is near zero. What do you check?** Anything that changes per request in the prefix (timestamps, IDs), non-deterministic serialization, a varying tool list, prefixes below the minimum size, and different models or settings between requests.
3. **How would you lay out a multi-turn agent's requests for caching?** Tools, system prompt and fixed documents first, then the history, with volatile content only in the newest turn; cache breakpoints at the end of the stable sections.
4. **A long-context model lets you send the whole corpus. Should you?** Usually not: cost and latency scale with tokens, and accuracy on buried details is lower; select and measure.
5. **How do you stop tool results from filling an agent's context?** Return only needed fields, truncate with a note, summarize or clear old results, and give each part a budget.
6. **When would you summarize history instead of trimming it?** When early turns hold information the conversation still needs; keep exact values out of the summary.
