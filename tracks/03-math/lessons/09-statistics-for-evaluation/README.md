# 3.9 Statistics for evaluation

**Time:** about 3.5 hours. **Prerequisites:** 3.5, 3.6.

**After this lesson you can:**

- Put a confidence interval on an accuracy or any other metric
- Decide whether a difference between two systems is real or noise
- Choose how many test examples you need
- Avoid the common ways evaluation results mislead

## Why it matters

"The new prompt scores 82% and the old one 79%, so we shipped it." On a test set of 100 examples, that three-point difference is well within noise. The new prompt may be no better, or worse.

This is the most common analytical mistake in applied AI work, and the most consequential, because every decision about prompts, models and retrieval settings rests on a comparison like it. LLM systems add a second source of noise on top of the usual one: the same input can produce different outputs on different runs. The statistics needed to handle this are not advanced. This lesson covers all of it.

## Concept

### A score is an estimate

Your test set is a sample from all the inputs your system could ever see. The accuracy you measure on it is an **estimate** of the true accuracy, and a different sample would have given a different number. The question is how different.

The **standard error** measures that. For a mean, it is the standard deviation of the individual scores divided by `√n`. For an accuracy `p` measured on `n` examples:

```
standard error = √( p(1 − p) / n )
```

For 80% on 100 examples: `√(0.8 × 0.2 / 100) = 0.04`, four percentage points.

### Confidence intervals

A **95% confidence interval** is a range built so that, across repeated experiments, it contains the true value 95% of the time. Roughly: the estimate plus or minus two standard errors.

| Test set size | 80% accuracy, 95% interval | Margin |
|---|---|---|
| 50 | 67.0% to 88.8% | ±10.9 points |
| 200 | 73.9% to 85.0% | ±5.5 points |
| 1,000 | 77.4% to 82.4% | ±2.5 points |
| 5,000 | 78.9% to 81.1% | ±1.1 points |

Two things to take from this table. First, with 50 examples, "80%" could plausibly be anything from 67% to 89%. Second, the margin shrinks with the square root of the sample size: to halve it you need four times as many examples.

The intervals above use the **Wilson** method. The simpler "plus or minus two standard errors" formula fails for small samples and for accuracies near 0% or 100%. If a system gets 20 out of 20 right, the simple formula gives an interval of exactly 100% to 100%, which is absurd. Wilson gives 83.9% to 100%: twenty successes are consistent with a true accuracy as low as 84%.

### The bootstrap

For accuracy there is a formula. For a 95th-percentile latency, a median, an F1 score or a ratio of two metrics, there usually is not. The **bootstrap** gives a confidence interval for anything:

1. Draw a new sample of the same size from your data, **with replacement**, so some examples appear twice and some not at all.
2. Compute the statistic on it.
3. Repeat a few thousand times.
4. Take the middle 95% of the results.

It works by treating your sample as a stand-in for the population and seeing how much the statistic moves when the sample changes. It is the most useful single technique in this lesson because it needs no formula and applies to any metric.

### Comparing two systems

You have systems A and B and you want to know whether B is better.

**Always use the same test examples for both**, and analyse the results as **pairs**. Some examples are easy and both systems get them right; some are hard and both fail. That shared difficulty is noise that has nothing to do with which system is better. Looking at the per-example *difference* cancels it out.

The **paired bootstrap** does this: resample examples, keeping each example's pair of scores together, and look at the difference in means each time. If the 95% interval of the difference excludes zero, the difference is unlikely to be noise.

**McNemar's test** is the classic alternative for right/wrong outcomes. It makes the logic very clear, because it looks only at examples where the two systems **disagree**:

| | B right | B wrong |
|---|---|---|
| **A right** | 138 | 2 |
| **A wrong** | 14 | 46 |

The 138 and 46 where they agree say nothing about which is better. Of the 16 disagreements, B wins 14 and A wins 2. If the systems were equally good, each disagreement would be a coin flip. Getting a 14-to-2 split or more extreme from fair coin flips has probability 0.004. That number is the **p-value**.

### What a p-value is

The p-value is the probability of seeing a result at least this extreme **if there were truly no difference**. A small value means the result would be surprising under "no difference", which is evidence against it. The conventional threshold is 0.05.

It is **not** the probability that there is no difference, and it says nothing about how *large* the difference is. A tiny, useless improvement can have a minuscule p-value given enough data. Always report the size of the difference with its interval, not only whether it is "significant".

### Worked example: same headline, opposite conclusions

Two experiments on 200 examples each.

**Experiment 1.** Accuracy goes from 70% to 76%. B alone is right on 14 examples; A alone on 2.

- Difference: +6 points. Paired interval: entirely above zero.
- McNemar p-value: 0.004.
- Conclusion: a real improvement.

**Experiment 2.** Accuracy goes from 70% to 71%. B alone is right on 8; A alone on 6.

- Difference: +1 point. Paired interval: about −2.5 to +4.5 points, straddling zero.
- McNemar p-value: 0.79.
- Conclusion: no evidence of any difference. An 8-to-6 split is what coin flips look like.

And a subtlety from experiment 1: the separate confidence intervals for 70% and 76% on 200 examples **overlap** (about 63%–76% and 70%–81%). Comparing those two intervals would suggest no clear difference, while the paired analysis is decisive. Pairing is far more sensitive, because it removes the variation that both systems share. Overlapping intervals do not mean "no difference" when the measurements are paired.

### How many examples do you need?

Turn the margin formula around. To measure an accuracy to within ±`m`:

```
n ≈ 1.96² × p(1 − p) / m²        worst case p = 0.5:   n ≈ 0.96 / m²
```

| Margin | Examples needed (worst case) |
|---|---|
| ±10 points | 97 |
| ±5 points | 385 |
| ±2 points | 2,401 |
| ±1 point | 9,604 |

A 50-example test set can detect only large effects. To see a two-point improvement reliably you need thousands of examples, or a paired design with many disagreements.

### Two sources of noise in LLM evaluation

Classic machine learning has one source of randomness: which examples are in the test set. LLM systems have a second: **the same input gives different outputs on different runs**. A single run per example mixes the two.

- Run each example several times, or at least repeat the whole evaluation with different seeds, and report the mean and standard deviation across runs.
- If run-to-run variation is as large as the difference between your systems, you have learned nothing yet.

### Multiple comparisons

Test 20 prompt variants against a baseline, each at the 0.05 threshold, and the chance that at least one looks "significantly better" by pure luck is `1 − 0.95²⁰ = 64%`. Picking the best of many variants and reporting its score is a reliable way to fool yourself.

Remedies: divide the threshold by the number of comparisons (the Bonferroni correction), and above all confirm the winner on **fresh data** that played no part in choosing it.

## Build it from scratch

[eval_statistics.py](eval_statistics.py), tested in [test_eval_statistics.py](test_eval_statistics.py). Run it to reproduce the interval table:

```bash
uv run python tracks/03-math/lessons/09-statistics-for-evaluation/eval_statistics.py
```

The paired bootstrap is the core tool, about ten lines:

```python
difference = b - a                                           # one number per example
indices = rng.integers(len(difference), size=(n_resamples, len(difference)))
means = difference[indices].mean(axis=1)                     # the mean difference in each resample
ci_low, ci_high = np.quantile(means, [0.025, 0.975])
```

McNemar's exact test counts the disagreements and asks how likely such a lopsided split is from fair coin flips:

```python
only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
n, k = only_a + only_b, min(only_a, only_b)
tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
return min(1.0, 2 * tail)
```

Three tests are worth reading closely:

- `test_interval_contains_the_truth_about_95_percent_of_the_time` checks the *meaning* of a confidence interval by simulation: across 2,000 simulated experiments with a true accuracy of 80%, the interval contains 80% about 95% of the time.
- `test_a_clear_improvement_is_detected` and `test_a_small_difference_on_few_disagreements_is_not_evidence` are the two experiments of the worked example.
- `test_pairing_is_more_sensitive_than_comparing_two_separate_intervals` asserts the subtlety: the separate intervals overlap, and the paired interval still excludes zero.

## In production

- **Report intervals, not bare numbers.** "82% ± 4" tells the reader how seriously to take it.
- **Keep a fixed evaluation set** and run every candidate on it, so that all comparisons are paired.
- **Split by purpose.** Use one set to iterate on prompts and another, untouched, to confirm the final choice. Iterating against a set makes its score optimistic.
- Evaluation frameworks and experiment trackers increasingly compute intervals for you; `scipy.stats` has `bootstrap`, `binomtest` and paired tests.
- **LLM judges** are noisy measuring instruments. Measure their agreement with human labels, correcting for chance agreement with Cohen's kappa (exercise 3), before trusting their scores.
- In online A/B tests the same reasoning applies to live traffic, with the added danger of stopping the test the moment the result looks good.
- A statistically real difference still has to be worth its cost. A one-point gain that doubles latency may be the wrong trade.

## Pitfalls

- **Comparing two numbers from small test sets** and acting on the difference.
- **Treating overlapping intervals as proof of no difference**, or non-overlapping as the only proof of one, when data is paired.
- **Reading a p-value as the probability the result is due to chance**, or as a measure of importance.
- **Picking the best of many variants** and reporting its score without correction or a fresh test set.
- **One run per example** for a non-deterministic system.
- **Tuning on the test set.** Each look leaks a little; many looks leak a lot.
- **A test set unlike production traffic.** Precise measurement of the wrong thing.
- **Averages that hide failures.** An overall 90% can conceal 40% on an important category. Break results down by segment, remembering that each segment has fewer examples and a wider interval.

## Exercises

See [exercises.md](exercises.md). Solutions: [eval_statistics_solutions.py](eval_statistics_solutions.py).

## Quiz

1. A system scores 80% on 100 examples. Roughly what is the 95% interval?
2. How much more data do you need to halve the margin of error?
3. Why analyse two systems on the same examples as pairs?
4. Which examples does McNemar's test use?
5. What does a p-value of 0.03 mean?
6. You try 30 prompts and one beats the baseline at p = 0.04. Why be sceptical?

<details>
<summary>Answers</summary>

1. About 71% to 87%.
2. Four times as much.
3. Pairing removes variation in example difficulty that affects both systems equally, making the comparison much more sensitive.
4. Only those where the two systems disagree.
5. If there were truly no difference, a result at least this extreme would occur about 3% of the time.
6. With 30 comparisons, at least one result that extreme is expected by chance alone: `1 − 0.95³⁰ ≈ 79%`.

</details>

## Interview questions

1. **How would you decide whether a new prompt is better than the old one?** Same evaluation set for both, paired analysis with a bootstrap interval or McNemar's test, report the effect size with its interval, repeat runs to account for sampling noise, confirm on held-out data.
2. **Your evaluation set has 100 examples. What can it tell you?** Accuracy to within roughly ±8 to ±10 points; only large differences are detectable; useful for catching regressions, not for small improvements.
3. **Explain a confidence interval and a p-value to a product manager.** A range that would contain the true value in 95 of 100 repeated experiments; how surprising the observed difference would be if nothing had changed.
4. **What is the multiple-comparisons problem?** Testing many variants makes a false positive likely; correct the threshold and validate the winner on fresh data.
5. **How do you evaluate a non-deterministic system?** Multiple runs per example or per seed, report mean and spread, separate run-to-run variance from sampling variance, and reduce randomness where possible.
6. **How would you validate an LLM-as-judge?** Compare with human labels on a sample, measure agreement beyond chance with Cohen's kappa, check for systematic biases, and re-validate when the judge model or prompt changes.
