# Exercises: 5.9 Distillation and synthetic data

Solutions are in [distillation_solutions.py](distillation_solutions.py).

## 0. By hand

1. A teacher's logits for three tokens are `[5, 2, 0]`. Without computing exactly, which token gains the most probability when the temperature goes from 1 to 3?
2. The teacher gives probabilities `[0.88, 0.12]` and the student `[0.5, 0.5]`. Compute the KL divergence from teacher to student, `Σ p ln(p / q)`.
3. A synthetic dataset has 2,000 examples and a judge model rejects 15%. You fine-tune on the rest and score 91% on 2,000 other synthetic examples and 78% on 200 real ones. Which number do you report, and what does the gap suggest?

<details>
<summary>Answers</summary>

1. The middle and last tokens gain; the top token loses. Softening moves probability from the leader to the rest.
2. `0.88 × ln(1.76) + 0.12 × ln(0.24) = 0.497 - 0.171 = 0.326`.
3. 78%, with its confidence interval (about ±6 points at n = 200). The gap suggests the synthetic data does not cover what real inputs look like: the generator's distribution differs from the real one.

</details>

## 1. Measure diversity

Write `distinct_ngrams(stories, n)`, distinct word n-grams divided by total, and `exact_duplicate_rate(stories)`. Compute both for teacher samples at temperatures 0.8, 1.0 and 1.3. Does higher temperature buy diversity? At what price?

<details>
<summary>Answer</summary>

Distinct 3-grams rise from 0.102 to 0.105 to 0.138, and the share of valid stories falls from 99% to 96% to 78%. Much of the extra "diversity" at high temperature is errors: new word sequences that are new because they are wrong.

</details>

## 2. Filter and report

Write `filter_report(stories)` returning the fraction kept and the diversity before and after. Why report what a filter removed and not only what it kept?

## 3. How much is enough?

Write `data_curve(sizes)`: train the student on 100, 400 and 1,500 teacher-written stories and report validation loss on real stories. Where do the returns diminish? How would you decide how many examples to generate for a real project?

<details>
<summary>Answer</summary>

1.221, 0.565 and 0.498. Most of the gain comes by 400. In a real project, plot this curve on your real test set and stop generating when it flattens; then improve diversity or filtering instead of volume.

</details>

## 4. Model collapse

Write `collapse(generations)`: each generation trains a fresh model only on stories sampled from the previous one. Track the valid rate and validation loss on real stories. Then repeat with a filter that keeps only valid stories at each generation. How much of the decline does filtering prevent?

## 5. The temperature of distillation

Train the student on the 150 real stories with soft labels at distillation temperatures of 1, 2 and 5, and with `alpha` of 0, 0.5 and 1. Which combination gives the lowest validation loss? What does `alpha = 1` reduce to?

## 6. A weaker teacher

Train the teacher for only 500 steps and repeat the main experiment. How much of the student's gain remains? Which rows suffer most?

## 7. Stretch: synthetic data with a real model

Using `aicourse.llm` (offline `MockLLM` by default; a real model only with the user's agreement to the cost), write a generator that produces varied question-answer pairs from ten seed examples by rotating a list of topics and difficulty levels through the prompt. Add a schema check and a duplicate filter, and report how many examples survive each step.
