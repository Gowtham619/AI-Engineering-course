# Exercises: 8.4 Query transformation

Solutions are in [query_transform_solutions.py](query_transform_solutions.py).

## 0. By hand

Write the transformed queries for each question, and name the transformation.

1. After "Does the Nova phone come with a charger?": "and how long does it take to charge?"
2. "Which costs more, the Atlas watch or the Terra earbuds?"
3. "What is the reset time of the product that uses the same charger as the Vela speaker?"
4. Retrieval with question 3 returns the Vela speaker's Compatibility section: "It uses the same charger as the Terra watch." What is the next query?

<details>
<summary>Answers</summary>

1. Rewriting: "how long does the Nova phone take to charge".
2. Decomposition: "what is the price of the Atlas watch" and "what is the price of the Terra earbuds".
3. Iterative retrieval, first hop: the question itself (or "which product uses the same charger as the Vela speaker").
4. "What is the reset time of the Terra watch."

</details>

## 1. Is HyDE's gain real?

Write `paired_hits` and `sign_test`, and test HyDE's recall@1 against the plain question. Is the gain significant at the 5% level? What would you need to decide?

<details>
<summary>Answer</summary>

5 questions improved and none got worse: p = 0.062, not significant at 5% with 90 questions. More questions would decide it; so would checking whether the gain survives in a hybrid retriever with reranking, where rank 1 matters less.

</details>

## 2. A router

Write `route(question)` and `routed_run`. Measure the router's own accuracy, then overall answer accuracy and calls per question against the baseline.

## 3. Multi-query with fusion

Write three paraphrases of each single-fact question (templates as a stand-in for a model), retrieve for each, and fuse with RRF (lesson 7.7). Does it beat the plain question at recall@1? What does it cost in retrievals?

## 4. Hop limits

Make a three-hop question type ("the battery life of the product that shares a charger with the product that shares a charger with X" does not work with pairs: design one that does, for example through accessories). Extend `iterative_run` to loop with a maximum number of hops, stopping when a hop adds no new chunks.

## 5. A rewrite that loses a constraint

Write a follow-up whose constraint the stand-in rewriter drops (for example "and is it waterproof, in IP terms?" or one that refers to two products). How would you test a rewriter for this in production?

## 6. Stretch: a real model

With the user's agreement to the cost (a few cents), set `AICOURSE_LLM=claude` and replace the stand-in `rewrite_followup` and `decompose` with real model calls using the prompts in their docstrings. Compare their outputs with the stand-ins on 20 questions.
