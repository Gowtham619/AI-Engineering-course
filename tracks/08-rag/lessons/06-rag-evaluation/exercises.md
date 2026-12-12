# Exercises: 8.6 RAG evaluation

Solutions are in [rag_eval_solutions.py](rag_eval_solutions.py).

## 0. By hand

A question has supporting sections A and B. Retrieval returns, in order: C, A, D, E, B.

1. Context recall, context precision, and reciprocal rank?
2. On 100 questions, system X is right on 80 and Y on 83. Y fixes 5 of X's failures and breaks 2 of its successes. Run a sign test on the 7 disagreements (two-sided). Is Y significantly better?

<details>
<summary>Answers</summary>

1. Recall 2/2 = 1.0; precision 2/5 = 0.4; reciprocal rank 1/2 = 0.5.
2. 5 against 2: p = 2 × (1 + 7 + 21) / 128 = 0.453. Not significant: 7 disagreements cannot separate a 3-point gain from chance.

</details>

## 1. How many questions?

Write `power(a, b, n)`: the share of random n-question subsets on which B is significantly better than A. Plot it for n from 25 to 140 for k=3 against k=5.

## 2. Diagnose failures

Write `diagnose(record)` that classifies each failure as a retrieval miss, a reader error or a false refusal, and tabulate by question kind. Where should the next week of work go?

<details>
<summary>Answer</summary>

Every failure at k=5 is a retrieval miss, almost all multi-hop. Retrieval for multi-hop questions (iterative retrieval, lesson 8.4, or an agent, lesson 8.8), not the prompt.

</details>

## 3. A better synthetic set

Make the synthetic generator paraphrase (vary the wording: "how heavy is", "what does it weigh") and filter out questions that name no product. Does it now rank BM25, hybrid and embeddings the way the real questions do?

## 4. Gate thresholds from data

Set each threshold to the current value minus twice its bootstrap standard error. Which thresholds end up loose because their group is small? What would you do about it?

## 5. Online metrics

Write a function that computes faithfulness and refusal rate from a log of (question, retrieved chunks, reply) records with no references. Simulate a regression (delete the refusal instruction) and show which online metric moves.

## 6. Stretch: an LLM judge

With the user's agreement to the cost, set `AICOURSE_LLM=claude` and judge correctness of 40 answers with the prompt "Does the answer match the reference? yes or no." Compare with `answer_correct`. Where do they disagree?
