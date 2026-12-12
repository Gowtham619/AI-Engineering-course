# 8.8 Agentic RAG

**Time:** about 3 hours. **Prerequisites:** 8.1 to 8.7, 6.4 (tool use). **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Expose retrieval, a catalogue and a structured store as tools an agent chooses between
- Run an agent loop that searches, reads, and searches again: routing, iterative retrieval and self-correction in one mechanism
- Compare an agent with single-shot RAG fairly, counting tool and model calls
- Bound an agent's cost and recognise the failure modes that come with autonomy

## Why it matters

Lessons 8.4 and 8.7 fixed hard question types one at a time: a rewrite step for follow-ups, a second hop for multi-hop questions, decomposition for comparisons, a table for aggregates, each with a router deciding which pipeline runs. Each fix was code a person wrote for a question type a person anticipated.

Agentic RAG hands those decisions to the model. Retrieval becomes a tool; the model decides what to search for, reads the results, and decides whether to search again, use another tool, or answer. One loop covers routing, iterative retrieval and self-correction, including for question types nobody wrote a pipeline for. The cost is more model calls, less predictable latency, and new failure modes.

## Concept

```
question -> [model] -> search_docs("...") -> passages -> [model] -> search_docs("...") -> passages -> [model] -> answer
                    \-> query_products(...) -> rows ------------/
                    \-> list_products() -> names --------------/
```

| Capability | Single-shot RAG | Agentic RAG |
|---|---|---|
| Routing | A classifier in front | The model picks a tool |
| Multi-hop | A fixed second hop | Searches until the passages answer the question |
| Self-correction | None | Notices empty or irrelevant results and retries differently |
| Structured questions | A separate pipeline | Another tool |
| Cost | One retrieval, one call | Several of each, varying per question |
| Predictability | High | Lower: needs limits and tracing |

**Good tools** for an agent: specific names and descriptions that say *when* to use them (the model reads them, lesson 6.4), a small fixed result size, results that say where they came from, and errors returned as results.

## Build it from scratch

[agentic_rag.py](agentic_rag.py) gives the agent three tools built with `aicourse.tooluse`: `search_docs(query)` (top three sections), `list_products()` and `query_products(field, kind)` (all products sorted by a field). The loop is `run_tool_loop` from lesson 6.4, unchanged.

The agent's decisions come from `SimRAGAgent`, a policy written as seven rules (in its docstring) that copy what a capable model does with these tools. That keeps the lesson offline and repeatable, and it is honest about what is being measured: the value of the *loop and the tools* given sensible decisions. A real model makes some decisions better and some worse; `ClaudeToolModel` runs the same loop and tools with one (exercise 6). Final answers come from the simulated reader.

The test set adds two question types to the 142: 20 single-fact questions with a misspelled product ("Nvoa phone") and 16 aggregate questions from lesson 8.7.

```bash
uv run python tracks/08-rag/lessons/08-agentic-rag/agentic_rag.py
```

A trace:

```
a trace: 'what is the warranty of the product that uses the same charger as the Cobalt phone'
   call   search_docs({"query": "what is the warranty of the product that uses the same charger as the Cobalt phone"})
   result ['Cobalt phone user guide > Compatibility', 'Cobalt phone user guide > Warranty', 'Atlas phone user guide > Compatibility']
   call   search_docs({"query": "what is the warranty of the Atlas phone"})
   result ['Atlas phone user guide > Warranty', 'Atlas phone user guide > Specifications', 'Atlas phone user guide > Overview']
   answer The warranty of the Atlas phone is 12 months. [4]
```

### Results

```
pipeline                    all  single  multi  compare  unanswerable  typo  aggregate  tools  model  recall
single-shot, k=5           0.65    1.00   0.17     0.90          1.00  0.00       0.00   1.00   1.00    0.86
single-shot, k=10          0.65    0.99   0.17     1.00          1.00  0.00       0.00   1.00   1.00    0.88
agent, search only         0.78    0.99   0.97     0.90          0.92  0.00       0.00   1.19   2.19    0.94
agent, all tools           0.97    0.99   0.97     0.90          0.92  0.95       1.00   1.41   2.41    0.98
agent, never stops early   0.98    0.99   1.00     0.90          0.92  0.95       1.00   1.42   2.42    0.99
```

(Columns condensed; "tools" is tool calls per question, "model" is model calls per question.)

- **Multi-hop: 0.17 to 0.97** with search alone. The agent searches a second time only when the first results reveal a partner product, so the average is 1.19 searches, not 2.
- **Typos and aggregates need tools beyond search.** With `list_products`, the agent notices the search found nothing about "Nvoa phone", looks up the names, and retries as "Nova phone" (0.00 to 0.95). With `query_products`, aggregates go to the table (0.00 to 1.00). More passages (k=10) fix neither.
- **Single-fact questions are unchanged**, as they should be: the agent answers after one search.
- **The cost**: 2.41 model calls per question against 1, so roughly 2.4 times the tokens of the reasoning model and more latency. Most of it is spent where it buys accuracy.
- **Stopping too soon**: the policy answers after one search 10% of the time when a second was needed; that costs one multi-hop question here. Real models do this too, more or less often depending on the model and the prompt.

### New failure modes

Two numbers got slightly *worse*. Unanswerable questions drop from 1.00 to 0.92: on one question the agent's extra searches gave the reader more distracting passages and it invented an answer. And one comparison fails although the agent found both weights. Its three searches gathered nine passages, and past eight the reader overlooks a middle one (lesson 8.5). Agents keep adding context, so prune it. From the solutions, keeping only passages about the products the resolved question names:

```
agent                all 0.978, compare 0.90, multi 1.00
agent with pruning   all 0.983, compare 1.00, multi 1.00
```

And a search budget:

```
  at most 1 searches: 0.826  1.22
  at most 2 searches: 0.933  1.41
  at most 3 searches: 0.978  1.42
  at most 4 searches: 0.978  1.42
```

Two searches recover most of the gain; beyond three nothing changes on these questions. Even one search beats single-shot RAG (0.83 against 0.65), because the product list and the table are separate tools.

## In production

- **Limits**: maximum steps, maximum searches, a token budget and a wall-clock timeout per question, with a graceful answer when a limit is hit (lesson 6.4's loop returns `step_limit`).
- **Trace every step** (Langfuse, LangSmith, OpenTelemetry; Track 11): queries, results, decisions, tokens. Agent failures are only diagnosable from traces.
- **Evaluate trajectories, not just answers**: did it search when it should, stop when it could, use the right tool? Track 9 covers agent evaluation.
- **Route easy questions around the agent**: a cheap classifier or the first search's confidence can send simple lookups down the single-shot path and save most of the cost.
- **Frameworks**: LangGraph (Track 11) models this loop as a graph with explicit states (retrieve, grade documents, rewrite, generate), which makes self-correction steps visible and testable; LlamaIndex and the Claude Agent SDK provide agent loops with retrieval tools.
- **Prune and summarise** gathered context before the final answer.

## Pitfalls

- **No step or search limit.**
- **Vague tool descriptions**, so the model searches when it should query the table, or never lists products.
- **Unbounded context growth** across searches.
- **Comparing an agent with a pipeline on accuracy alone**, without tool calls, model calls and latency.
- **Letting the agent answer from memory** when searches fail; keep the refusal instruction.
- **No traces.**

## Exercises

See [exercises.md](exercises.md). Solutions: [agentic_rag_solutions.py](agentic_rag_solutions.py).

## Quiz

1. How does an agent cover routing, iterative retrieval and self-correction with one mechanism?
2. Why does the agent average 1.19 searches rather than 2 on the full test set?
3. Why did k=10 not fix typo or aggregate questions?
4. What made the agent fail a comparison although it had found both weights?
5. What does a search budget of two cost and buy here?
6. What should you measure besides accuracy when comparing an agent with single-shot RAG?

<details>
<summary>Answers</summary>

1. The model chooses which tool to call and whether to call again after reading results, so routing is tool choice, iteration is repeated search, and self-correction is a retry after poor results.
2. It searches again only when the first results reveal it must (a partner product, a missing weight, an unknown name); most questions need one search.
3. More passages for a query with a misspelled name or an aggregate question still do not contain the answer: one needs the right name, the other needs every product.
4. Three searches put nine passages in the context; the reader overlooked one in the middle and refused. Pruning fixed it.
5. 1.41 tool calls per question on average, and accuracy from 0.83 (one search) to 0.93.
6. Tool calls, model calls, tokens, latency (and its variance), refusal behaviour, and trajectories.

</details>

## Interview questions

1. **What is agentic RAG and when is it worth it?** Retrieval as tools in an agent loop; worth it when questions need multiple or adaptive retrievals or several sources; not for simple lookups.
2. **How do you stop an agent from looping or costing too much?** Step, search, token and time limits; graceful answers at a limit; route easy questions around it; monitor cost per question.
3. **How does an agent self-correct in retrieval?** It judges results (empty, off-topic, missing an entity) and retries with a rewritten query, another tool or a different source.
4. **How do you evaluate an agentic RAG system?** Answer metrics by question type plus cost and trajectory metrics (tool choice, number of steps, stopping), from traces.
5. **Agent or fixed pipeline with a router?** A pipeline when question types are known and stable (cheaper, predictable); an agent when they vary or need adaptive multi-step retrieval; measure both.
6. **What new failure modes do agents introduce?** Stopping too soon or too late, wrong tool choice, context growth, loops, and higher variance in cost and latency.
