# 8.4 Query transformation

**Time:** about 3 hours. **Prerequisites:** 8.1 to 8.3. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Rewrite conversational follow-ups into standalone queries
- Use HyDE (hypothetical document embeddings) and know when it helps
- Decompose comparison questions into one sub-query per entity
- Run iterative, multi-hop retrieval where each hop's results write the next query
- Route questions to the right transformation, and count what it costs

## Why it matters

Users do not write queries for your index. They ask follow-ups ("and how much does it weigh?"), compare things ("which is heavier, A or B?"), and ask questions whose key entity is only described ("the product that uses the same charger as the Nova phone"). Retrieving with the raw question fails in each case, however good the index is. Lesson 8.3 ended with multi-hop accuracy stuck at 0.17 for every chunker: the fix is not in the chunks, it is in the query.

Query transformation uses a model call (or several) *before* retrieval to turn the user's question into the queries the index can answer.

## Concept

| Transformation | Fixes | Cost |
|---|---|---|
| **Rewriting** | Follow-ups with pronouns and missing context; typos; vague wording | One cheap call |
| **HyDE** | Questions whose wording is far from the documents' | One call; latency |
| **Multi-query** | Ambiguous questions; low recall | Several retrievals; fusion (lesson 7.7) |
| **Decomposition** | Comparisons and questions with several parts | One call; one retrieval per part |
| **Iterative (multi-hop)** | Questions whose entity is only described, found by an earlier hop | One retrieval and call per hop; sequential latency |
| **Step-back** | Very specific questions that need general background | One call |
| **Routing** | Choosing among the above, or among indexes | One cheap classification |

**HyDE** asks a model to write the passage that would answer the question, with no sources, then searches with that passage (or question plus passage). The hypothetical answer is often *wrong* in its facts, and that does not matter: it is used only for its wording, which looks more like a document than the question does. It is never shown to the user.

**Iterative retrieval**: retrieve, read, and if the passages reveal what the question was really about ("the Atlas tablet uses the same charger as the Quill phone"), rewrite the question ("what is the warranty of the Quill phone") and retrieve again.

## Build it from scratch

[query_transform.py](query_transform.py) implements each transformation. Each would be one model call in production; here each is a small function that does what the model would be prompted to do, with the prompt in its docstring, so the experiment is offline and repeatable. The index is the one lesson 8.2 recommended, section chunks with table rows as sentences (`aicourse.rag.guide_chunks`). Retrieval numbers are real; answers come from the simulated reader.

```python
def iterative_run(question, retriever, llm, k=3):
    first = retriever.search(question, k)
    rewritten = next_hop(question, first)          # "... the product that uses the same charger as the Atlas tablet"
    if rewritten is None:                          #  -> "... the Quill phone", read from the Compatibility section
        return Run(read(question, first, llm), first, 1)
    second = retriever.search(rewritten, k)
    return Run(read(rewritten, dedupe(second + first)[:2 * k], llm), dedupe(first + second), 2)
```

```bash
uv run python tracks/08-retrieval-augmented-generation/lessons/04-query-transformation/query_transform.py
```

### Follow-up questions

The 66 single-fact questions about battery, warranty, reset, weight and price, asked as follow-ups after a first question about the same product:

```
   as asked               recall@3 0.11  correct 0.00   (n=66)
   rewritten standalone   recall@3 1.00  correct 1.00   (n=66)
   example: 'what is the water resistance of the Umbra tablet' then 'and how long does its battery last' -> "how long does the Umbra tablet's battery last"
```

"and how long does its battery last" retrieves battery sections of random products. Every chat-style RAG system needs this step; it is the cheapest win in the lesson.

### HyDE

```
   recall@1: question 0.72   question + hypothetical answer 0.78
   recall@3: question 0.99   question + hypothetical answer 0.99
   example: 'what warranty does the Fjord camera come with' -> hypothetical 'The warranty of the Fjord camera is 17 months.'
   34 of 90 hypothetical answers were refusals (no expansion)
```

The hypothetical answer has the wrong number (the Fjord camera's warranty is 24 months) and still helps: its sentence shape ("The warranty of the X is") matches the documents. The gain at rank 1 is small (5 questions improved, none worse, sign test p = 0.062, from the solutions) and disappears at rank 3, where the plain question already finds nearly everything. HyDE is worth trying when questions and documents are worded very differently (short questions against long technical prose, or across languages); it adds a model call to every query's latency.

### Comparisons and multi-hop questions

```
   pipeline               kind      recall  correct  calls  chunks
   baseline               compare     0.80     0.70    1.0     3.0
   baseline, k=6          compare     0.95     0.90    1.0     6.0
   decomposed             compare     1.00     1.00    1.0     2.0
   decomposed, k=6        compare     1.00     1.00    1.0     6.0
   baseline               multi       0.50     0.17    1.0     3.0
   baseline, k=6          multi       0.50     0.17    1.0     6.0
   iterative              multi       1.00     1.00    2.0     5.9
   baseline               single      0.99     0.99    1.0     3.0
   iterative              single      0.99     0.99    1.0     3.0
```

- **Decomposition** finds both products' specifications with *two* chunks, where the raw question needed six to get close. One query mixing two products splits its relevance between them; one query per product does not.
- **More context does not fix multi-hop**: recall stays at 0.50 at k=6, because no amount of searching for "the product that uses the same charger as the Cobalt phone" finds the Atlas phone's warranty. The second hop needs a query that names the Atlas phone, and only the first hop's results can supply it.
- **Iterative retrieval** reaches recall 1.00 at twice the model calls. Single-fact questions take one hop and are unaffected.
- **Answer accuracy of 1.00 is the simulator's**, which answers the rewritten single-product question perfectly. Real models also find a rewritten, explicit question easier than a chained one, but not perfectly; the retrieval columns are the trustworthy ones.

Earlier, with the specification tables left as raw tables, comparisons scored 0.00 for every pipeline: retrieval found the sections only 0 to 15% of the time. Query transformation cannot rescue a bad index; fix ingestion first (lesson 8.2).

### Routing

From the solutions: classify each question, send comparisons to decomposition, multi-hop questions to iterative retrieval, everything else to plain retrieval:

```
pipeline       all  single  multi  compare  unanswerable  calls
baseline      0.79    0.99   0.17     0.70          0.92   1.00
routed        0.99    0.99   1.00     1.00          0.92   1.21
```

Paying the extra calls only where they help keeps the average at 1.21 calls per question. The keyword router is right on all 142 questions because the questions come from templates; a real router is a model call with real errors, and a misrouted multi-hop question loses everything iterative retrieval gained, so evaluate the router on its own.

## In production

- **Rewrite every follow-up** in a conversation, with the last few turns as context, and log the rewritten query: it is what retrieval actually saw.
- **Use a small, fast model** for rewriting, routing and decomposition; they are easy tasks and sit on the latency path.
- **Bound iterative retrieval**: a maximum number of hops, and stop when a hop adds nothing new. Lesson 8.8 turns this into an agent that decides for itself.
- **Multi-query with fusion** (several paraphrases, results fused with RRF) is a common default in frameworks; measure it, since every extra query costs retrieval time.
- **Keep the original question** for the final answer step, or answer the rewritten one, and test which reads better; never lose the user's constraints in a rewrite.

## Pitfalls

- **Retrieving with the raw follow-up.**
- **Showing HyDE's hypothetical answer** to the user, or letting it into the context as if it were a source.
- **Asking for more chunks** to fix a multi-hop question.
- **Rewrites that drop constraints** ("in 2024", "for the EU version").
- **Transforming every query** when only some types benefit: latency and cost for nothing.
- **Unevaluated routers.**

## Exercises

See [exercises.md](exercises.md). Solutions: [query_transform_solutions.py](query_transform_solutions.py).

## Quiz

1. Why does a follow-up like "and how much does it weigh" retrieve the wrong passages?
2. HyDE's hypothetical answers are often factually wrong. Why does that not matter?
3. Why does decomposition find both products with fewer chunks than the raw comparison question?
4. Why does raising k not fix multi-hop questions?
5. What does iterative retrieval cost?
6. Why route rather than apply every transformation to every question?

<details>
<summary>Answers</summary>

1. It names no product, so retrieval matches the attribute in any product's guide.
2. It is used only to search, for its document-like wording, and is never shown or used as a source.
3. One query mentioning two products splits its relevance between them; one query per product ranks each product's section first.
4. The missing passage is about a product the question does not name, so no ranking of the raw question favours it; the name only appears in the first hop's results.
5. One extra retrieval and model call per hop, run sequentially, so latency adds up.
6. Most questions gain nothing from the extra calls; routing spends them only where they help (1.21 calls per question on average here).

</details>

## Interview questions

1. **How do you handle follow-up questions in a RAG chatbot?** Rewrite each one into a standalone query using the conversation, retrieve with that, and log it.
2. **What is HyDE and when would you use it?** Search with a model-written hypothetical answer; useful when questions and documents are worded very differently; adds a call of latency; measure the gain.
3. **How would you answer "which is cheaper, A or B?" with RAG?** Decompose into one query per product, retrieve for each, answer from both.
4. **How does multi-hop retrieval work?** Retrieve, read the passages for the missing entity, rewrite the query, retrieve again; bound the number of hops.
5. **What does query transformation cost, and how do you control it?** Extra model calls and latency; use small models and route so only the question types that benefit pay.
6. **Your RAG system fails on comparison questions even with transformations. What do you check first?** Whether the index can find each entity's facts alone, for example tables that do not name their subject (an ingestion problem).
