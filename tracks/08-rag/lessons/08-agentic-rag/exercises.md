# Exercises: 8.8 Agentic RAG

Solutions are in [agentic_rag_solutions.py](agentic_rag_solutions.py).

## 0. By hand

For each question, list the tool calls a good agent makes with `search_docs`, `list_products` and `query_products`, and count model calls (one per decision plus the answer).

1. "How long does the battery of the Terra watch last?"
2. "What is the price of the product that uses the same charger as the Vela speaker?"
3. "Which tablet is the cheapest?"
4. "What warranty does the Qiull phone come with?"

<details>
<summary>Answers</summary>

1. search_docs(question); 2 model calls.
2. search_docs(question), which returns the Vela speaker's Compatibility section naming the partner; search_docs("what is the price of the <partner>"); 3 model calls.
3. query_products(field="price", kind="tablet"); 2 model calls.
4. search_docs(question), which finds nothing about a "Qiull phone"; list_products(); search_docs("what warranty does the Quill phone come with"); 4 model calls.

</details>

## 1. A search budget

Write `budget_sweep` for budgets of 1 to 4 searches. Where does the curve flatten, and why does a budget of one still beat single-shot RAG?

## 2. Prune the context

Write `PruningAgent`, which keeps only passages about the products named in the resolved question before answering. Measure all question kinds. Could pruning ever hurt?

<details>
<summary>Answer</summary>

Yes: if the resolved question names the wrong product (a bad hop), pruning removes the passages that might have rescued it, and a question that names no product falls back to all passages. Measure it on every kind.

</details>

## 3. Route around the agent

Send questions to single-shot RAG when the first search's top result is from the product named in the question and contains the attribute asked about; otherwise continue with the agent. How many model calls per question does it save, and what does it cost in accuracy?

## 4. A grading step

Add a step that grades each search result as relevant or not (a stand-in for a model call: does the passage mention the product and attribute?) and rewrites the query when none is relevant. This is the "corrective RAG" pattern. Which question kinds does it help?

## 5. Trajectory evaluation

For each question kind, write the expected sequence of tool names, and score each trajectory: exact match, extra calls, missing calls. Which kinds have the most extra calls?

## 6. Stretch: a real model

With the user's agreement to the cost (roughly a few dollars for the full set; start with 20 questions), set `AICOURSE_LLM=claude` and run `run_tool_loop(ClaudeToolModel(), SYSTEM, question, toolbox.tools())`. Compare its accuracy, tool calls and trajectories with `SimRAGAgent` on the same questions.
