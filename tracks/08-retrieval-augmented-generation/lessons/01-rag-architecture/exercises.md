# Exercises: 8.1 RAG architecture

Solutions are in [rag_basics_solutions.py](rag_basics_solutions.py).

## 0. By hand

1. A RAG system's retrieval recall at k = 5 is 0.80 and, when the supporting passage is retrieved, its reader answers correctly 95% of the time. Roughly what answer accuracy should you expect? Which half would you improve first?
2. Each chunk is about 30 tokens and the fixed part of the prompt 150 tokens. What is the prompt size at k = 5 and k = 50? At $4 per million input tokens, what does a million questions cost at each?
3. For each scenario, pick RAG, fine-tuning or a long context: (a) a 40-page employee handbook that changes once a year; (b) 2 million support articles updated daily; (c) replies must follow a strict house style.

<details>
<summary>Answers</summary>

1. About `0.80 × 0.95 = 0.76`, plus whatever the reader gets right without the passage. Retrieval: it loses 20 points, the reader 4.
2. 300 and 1,650 tokens: $1,200 and $6,600 per million questions.
3. (a) Long context, cached; RAG also works. (b) RAG. (c) Fine-tuning or a strong prompt, combined with RAG for the facts.

</details>

## 1. Failure attribution

Write `failure_attribution(docset, index, llm, k)`, classifying every question as correct, retrieval miss or reader error. Run it for k = 3, 5 and 10. Which kind of failure grows with k, and why?

## 2. Cost per answer

Write `cost_per_answer(prompt_tokens, answer_tokens, input_price, output_price)`. Compute the cost of a million answers at k = 5 and k = 20.

## 3. Without the refusal instruction

Remove "If the sources do not contain the answer, say you don't know" from the instructions and rerun the table. Which column changes, and what does it mean for users?

<details>
<summary>Answer</summary>

Accuracy on unanswerable questions falls (the reader invents colours, screen sizes and wireless-charging support), and so does accuracy on retrieval misses, where it now guesses instead of refusing. Users get confident wrong answers instead of "I don't know".

</details>

## 4. Chunks from other products

For the top-10 configuration, count how many wrong answers quote a value that belongs to a different product. What instruction is meant to prevent this, and what would prevent it more reliably?

## 5. A different retriever

Replace the hybrid retriever with BM25 only and with embeddings only. Compare recall and accuracy by question kind.

## 6. Stretch: a real model

With the user's agreement to the cost (142 questions, a few hundred tokens each), run the top-5 pipeline with `AICOURSE_LLM=claude`. Compare accuracy by question kind with the simulated reader. Where does the real model do better, and where worse?
