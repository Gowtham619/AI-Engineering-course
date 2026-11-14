# Exercises: 5.5 Pretraining and foundation models

Solutions are in [pretraining_solutions.py](pretraining_solutions.py).

## 0. By hand

1. A model has 1 billion parameters and is trained on 20 billion tokens. How many FLOPs is that? At `1.4e18` useful operations per GPU-hour, how many GPU-hours?
2. The same model generates 1,000 tokens. Roughly how many FLOPs, ignoring the prompt?
3. Stored at 16 bits per parameter, how many gigabytes are a 7-billion-parameter model's weights? At 4 bits?

<details>
<summary>Answers</summary>

1. `6 × 1e9 × 20e9 = 1.2e20` FLOPs, about 86 GPU-hours.
2. `2 × 1e9 × 1,000 = 2e12`. Training on one token costs three times as much as generating one.
3. 14 GB and 3.5 GB.

</details>

## 1. Spend a budget

Write `compute_optimal_model(budget_flops)` returning the parameter count and token count that spend the budget at 20 tokens per parameter. What model does `1e21` FLOPs buy? If the budget grows 100 times, how much larger is the model?

<details>
<summary>Answer</summary>

`N = sqrt(budget / 120)`. `1e21` FLOPs gives about 2.9 billion parameters on 58 billion tokens. A hundred times the budget gives a model ten times larger.

</details>

## 2. Over- or under-trained?

Write `tokens_per_parameter(parameters, tokens)`. Compute it for GPT-3 (175 billion parameters, 300 billion tokens) and for a 70-billion-parameter model trained on 15 trillion tokens. Which is far from the 20-to-1 rule, in which direction, and what might explain each choice?

<details>
<summary>Answer</summary>

GPT-3: 1.7, much too little data for its size by this rule; it predates the result. The 70B model: 214, far more data than compute-optimal. That is deliberate: training longer makes a model of a given size better, and a smaller model is cheaper to serve to millions of users.

</details>

## 3. MinHash

Comparing every pair of documents' shingle sets is quadratic in the number of documents and each comparison is large. Write `minhash(text, n_hashes)`: for each of `n` hash functions, keep the smallest hash value over the text's shingles. Then `estimated_jaccard(a, b)` is the fraction of positions where two signatures agree. Check the estimate against the true Jaccard similarity. How does the accuracy depend on `n_hashes`?

<details>
<summary>Answer</summary>

The probability that two sets share the same minimum under a random hash equals their Jaccard similarity, so the agreement rate is an unbiased estimate. Its standard error is about `sqrt(J(1-J)/n)`: with 64 hashes roughly ±0.06, with 256 about ±0.03. Signatures are small and fixed-size, and locality-sensitive hashing on them finds candidate pairs without comparing everything.

</details>

## 4. How much text is that?

Write `corpus_scale(tokens)` converting a token count into words, books of 90,000 words, and years of non-stop reading at 250 words a minute. Apply it to 15 trillion tokens.

## 5. Epochs

Write `epochs(steps, batch_size, context, corpus_tokens)`. How many passes over its corpus did lesson 5.3's training make? Large models typically make about one pass. Why can they, and why could the lesson's model not?

<details>
<summary>Answer</summary>

About 47 passes. A large corpus has enough tokens that one pass is all the compute budget allows, and each token is new, so there is little overfitting. A tiny corpus must be reused many times to supply enough gradient steps, which is why the lesson's model began to overfit at 3,000 steps.

</details>

## 6. Extend the data-scaling experiment

Run `data_scaling` with a model half the width and one twice the width. For which data sizes does the larger model win on validation loss? Relate what you see to the tokens-per-parameter rule.

## 7. Stretch: a quality classifier

Label 40 short documents as keep or drop by hand, including spam, boilerplate and good prose. Train lesson 3.8's logistic regression on simple features (length, fraction of letters, ratio of distinct words, mean word length). Compare it with the hand-written rules in `quality_problem`.
