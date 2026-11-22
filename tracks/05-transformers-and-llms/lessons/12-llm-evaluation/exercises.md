# Exercises: 5.12 LLM evaluation

Solutions are in [eval_harness_solutions.py](eval_harness_solutions.py).

## 0. By hand

1. Normalize `"The Red Ball."` and compute exact match and token F1 against the reference `"ball"`.
2. A system scores 160 of 200. What is the approximate 95% interval?
3. Systems A and B are run on the same 300 cases. Both are right on 220, both wrong on 40, only A is right on 15, only B on 25. What are their accuracies? Which cases does McNemar's test use?
4. Two raters label 100 answers. Both say "correct" on 85, both "incorrect" on 5, and they disagree on 10, split evenly. Compute the raw agreement and Cohen's kappa.

<details>
<summary>Answers</summary>

1. `"red ball"`. Exact match 0. F1: precision 1/2, recall 1/1, so `2 × 0.5 × 1 / 1.5 = 0.67`.
2. 80% ± `1.96 × sqrt(0.16 / 200)` = ± 5.5 points.
3. A: 235/300 = 78.3%. B: 245/300 = 81.7%. Only the 40 disagreements, 15 against 25.
4. Raw agreement 90%. Each rater says "correct" 90 times out of 100, so chance agreement is `0.9 × 0.9 + 0.1 × 0.1 = 0.82`. Kappa = `(0.90 - 0.82) / (1 - 0.82) = 0.44`.

</details>

## 1. How many cases?

Write `cases_for_margin(p, margin)`. How many cases give ±5, ±3 and ±1 points at 80% accuracy? At 50%, why is the number larger?

## 2. Power

Write `detection_rate(p_a, p_b, n)`: simulate many evaluations of two systems on `n` shared cases and report how often McNemar's test finds the better one significantly better. How many cases do you need to detect 80% against 83% at least 80% of the time? What does the function return when the two accuracies are equal, and why should it be close to 5%?

<details>
<summary>Answer</summary>

Between 500 and 600 cases: 500 gives 73%, 600 gives 87%, 1,000 gives 98%, and 200 only 32%. With equal accuracies the test should declare a winner only at its false-positive rate, and since we count only "B better" the rate should be at most about 2.5% to 5%. If it is much higher, the test or the simulation is wrong.

</details>

## 3. An interval for any metric

Exact match has a formula for its interval. F1 does not. Write `bootstrap_interval(values)` and use it on *chatty*'s F1 scores.

## 4. Correct for the judge

A judge passes 70% of answers. On a labelled sample it passes 92% of correct answers (sensitivity) and fails 85% of incorrect ones (specificity). Write `corrected_accuracy(judged_rate, sensitivity, specificity)` and estimate the true accuracy. Derive the formula.

<details>
<summary>Answer</summary>

If the true accuracy is `t`, the judge passes `t × sens + (1 - t)(1 - spec)` of answers. Solving for `t`: `t = (judged + spec - 1) / (sens + spec - 1)`. Here `(0.70 + 0.85 - 1) / (0.92 + 0.85 - 1) = 0.714`. The judge's 70% understates the true 71.4% slightly. With a more lenient judge the correction is larger, and it can go either way.

</details>

## 5. The weakest slice

Write `worst_slice(report, metric)` returning the tag with the lowest score. Then add a second kind of tag to every case, for example whether the story opens with the character's name, and find the weakest combination of the two tags. How many cases does that slice contain, and how wide is its interval?

## 6. A better contamination check

The 8-word check raised 60 false alarms because the stories share templates. Change `contaminated` to ignore n-grams that appear in many *different* training documents (they are templates, not leaks), and keep the 8-word length. Does it now separate the leaked cases?

## 7. Fix the judge

Change `biased_pairwise_judge` so that it is called twice per pair, once in each order, and returns a verdict only when the two agree, and "tie" otherwise. Measure how often it now prefers *chatty* over *careful*. What does a debiased judge cost?

## 8. Stretch: evaluate a real model

With the user's agreement to the cost, set `AICOURSE_LLM=claude` and run 100 of the lesson's cases through a real model with a short instruction to answer in one word. Score it with all three metrics. Then use `llm_judge` with the same model as judge and measure kappa against "contains". Report the number of unparsable verdicts.
