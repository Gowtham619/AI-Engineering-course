# Exercises: 3.9 Statistics for evaluation

Solutions are in [eval_statistics_solutions.py](eval_statistics_solutions.py).

## 0. By hand

1. A model answers 45 of 60 questions correctly. Estimate the standard error of its accuracy and a rough 95% interval using plus or minus two standard errors.
2. Two prompts are tested on the same 300 examples. They disagree on 20: prompt B alone is right on 15, prompt A alone on 5. Without computing an exact p-value, is this likely to be noise? What would noise look like?
3. You want to detect whether accuracy is above 90% to within ±3 points. About how many examples do you need, using `p = 0.9`?

<details>
<summary>Answers</summary>

1. `p = 0.75`; standard error `√(0.75 × 0.25 / 60) ≈ 0.056`; interval roughly 64% to 86%.
2. Probably not noise: 15 against 5 is a lopsided split of 20 fair coin flips (the exact two-sided p-value is about 0.04). Noise would look like something near 10 against 10.
3. `1.96² × 0.9 × 0.1 / 0.03² ≈ 385`.

</details>

## 1. Permutation test

Write `permutation_test(a, b)` for paired scores. If the two systems were interchangeable, swapping their scores on any example would not matter. So randomly flip the sign of each per-example difference, many times, and count how often the mean difference is at least as large in magnitude as the one observed. That fraction is the p-value.

Run it on the lesson's two experiments and compare with McNemar's test.

## 2. Many comparisons

Write `chance_of_false_alarm(n_tests, alpha)`: the probability that at least one of `n` comparisons with no real effect appears significant. Then write `bonferroni(p_values, alpha)` returning which results survive when the threshold is divided by the number of tests.

You tested four prompt variants and got p-values 0.04, 0.001, 0.02 and 0.3. Which would you report as improvements?

<details>
<summary>Answer</summary>

Only the second. The corrected threshold is 0.05 / 4 = 0.0125. The 0.04 and 0.02 results would each have looked significant alone, but with four attempts results like that are expected by chance.

</details>

## 3. Agreement beyond chance

An LLM judge and a human both label 100 answers as good or bad. They agree on 82. Is the judge reliable?

Write `cohens_kappa(rater_a, rater_b)`: observed agreement minus the agreement expected by chance, divided by one minus the chance agreement. Compute it for the case where both raters say "good" 90% of the time and agree on 82 items.

<details>
<summary>Answer</summary>

Kappa is 0. Two raters who each say "good" 90% of the time, independently, agree on `0.9 × 0.9 + 0.1 × 0.1 = 82%` of items by chance alone. The 82% agreement is exactly what guessing would produce. When one label dominates, raw agreement is nearly meaningless; kappa corrects for it.

</details>

## 4. Run-to-run variation

Write `seeds_summary(scores)` returning the mean and sample standard deviation of a metric over repeated runs. A system scores 0.71, 0.74, 0.69, 0.73, 0.73 across five runs on the same test set. A colleague's variant scored 0.75 on a single run. Is the variant better?

<details>
<summary>Answer</summary>

Unknown. The mean is 0.72 with a standard deviation of 0.02, so a single run at 0.75 is within about one and a half standard deviations of the baseline's own run-to-run noise. The variant needs several runs too, and then a comparison of the two sets of runs.

</details>

## 5. Check the coverage

The lesson tests that the Wilson interval contains the true accuracy about 95% of the time. Implement the simple interval, `p ± 1.96 × √(p(1 − p) / n)`, and measure its coverage by simulation for a true accuracy of 0.98 with `n = 30`. How far below 95% does it fall, and why?

<details>
<summary>Answer</summary>

It falls far short, to roughly half. With a true accuracy of 0.98 and 30 examples, the model often gets all 30 right. The simple formula then gives a standard error of zero and an interval of exactly 100% to 100%, which never contains 98%. This is the failure Wilson's method avoids.

</details>

## 6. Stretch: evaluate an evaluation

Take a small labelled classification set (lesson 1.9's tickets, or 3.5's spam messages, extended to at least 100 examples). Evaluate two classifiers on it, such as Naive Bayes with and without smoothing. Report each accuracy with a Wilson interval, the paired difference with a bootstrap interval, and McNemar's p-value. Write the three-sentence summary you would send to a teammate.
