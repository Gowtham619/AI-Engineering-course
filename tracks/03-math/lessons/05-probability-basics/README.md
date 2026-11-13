# 3.5 Probability basics

**Time:** about 3 hours. **Prerequisites:** Track 1.

**After this lesson you can:**

- Work with joint, marginal and conditional probabilities
- Apply Bayes' rule and explain why base rates matter
- Compute expectation and variance
- Reason about how reliability compounds across the steps of a pipeline

## Why it matters

A language model is a probability machine. Given the text so far, it outputs a probability for every possible next token: a conditional distribution. Generating text is sampling from it. Training is making the observed text more probable. You cannot read a model's output, a loss curve or an evaluation result without the vocabulary in this lesson.

Probability also governs the systems you build around models. If each step of an agent succeeds 95% of the time, a ten-step task succeeds only 60% of the time. That one calculation explains most of why agents are hard, and it is in this lesson.

## Concept

### Probability and distributions

A probability is a number from 0 to 1. A **distribution** assigns a probability to every possible outcome, and the probabilities sum to 1. A fair die: each face has probability 1/6.

A model's output for the next token is exactly this: a distribution over its vocabulary, perhaps 100,000 outcomes.

### Expectation and variance

The **expectation** is the long-run average: each value times its probability, summed.

```
E[die] = (1 + 2 + 3 + 4 + 5 + 6) / 6 = 3.5
```

The **variance** is the expected squared distance from the mean, and its square root is the **standard deviation**, in the same units as the values. For the die, the variance is 35/12 ≈ 2.92 and the standard deviation about 1.71.

Expectation tells you the average cost, latency or score. Variance tells you how much individual cases differ from it, which is often what users actually notice.

### Joint, marginal, conditional

Take two things that vary together: the weather, and whether the bus is late.

| | Late | On time | Total |
|---|---|---|---|
| **Rain** | 0.20 | 0.10 | 0.30 |
| **Dry** | 0.10 | 0.60 | 0.70 |
| **Total** | 0.30 | 0.70 | 1.00 |

- **Joint** probability: both together. `P(rain and late) = 0.20`.
- **Marginal** probability: one, ignoring the other. Sum a row or column: `P(rain) = 0.30`, `P(late) = 0.30`.
- **Conditional** probability: one, *given* the other. Restrict to the matching row and rescale:

```
P(late | rain) = P(rain and late) / P(rain) = 0.20 / 0.30 = 0.67
```

Compare that with `P(late) = 0.30` overall. Knowing it is raining more than doubles the chance. The bar reads "given": the right-hand side is what you know.

The order matters. `P(late | rain)` and `P(rain | late)` are different questions. Here both happen to equal 0.67, but only because `P(rain)` and `P(late)` are equal; in general they differ, and confusing them is one of the most common reasoning errors there is.

### Independence

Two events are **independent** if knowing one tells you nothing about the other: `P(A | B) = P(A)`, or equivalently `P(A and B) = P(A) · P(B)`. Rain and lateness are not independent. Two separate coin flips are.

For independent events, probabilities multiply. This is the source of compounding:

```
P(all 10 steps succeed) = 0.95¹⁰ = 0.60
```

A 95% reliable step sounds good. Ten of them in a row fail four times in ten. Fifty steps at 99% each succeed only 60% of the time. Long chains demand very high per-step reliability, or the ability to detect and recover from failures.

### Bayes' rule

Bayes' rule turns `P(evidence | hypothesis)`, which you usually know, into `P(hypothesis | evidence)`, which you want:

```
P(H | E) = P(E | H) · P(H) / P(E)
```

- `P(H)` is the **prior**: what you believed before the evidence.
- `P(E | H)` is the **likelihood**: how probable the evidence is if the hypothesis is true.
- `P(H | E)` is the **posterior**: what you believe afterwards.

### Worked example: the base rate

A classifier flags content as policy-violating. It catches 90% of real violations and wrongly flags 5% of acceptable content. Only 1% of content violates the policy. A piece of content is flagged. How likely is it to be a real violation?

Most people answer "about 90%". Work it out for 10,000 pieces of content:

| | Flagged | Not flagged | Total |
|---|---|---|---|
| **Violating** (1%) | 90 | 10 | 100 |
| **Acceptable** (99%) | 495 | 9,405 | 9,900 |
| **Total** | 585 | 9,415 | 10,000 |

Of the 585 flagged items, only 90 are real violations:

```
P(violating | flagged) = 90 / 585 = 15.4%
```

The classifier is accurate, and still five out of six flags are false alarms, because acceptable content is so much more common. This is the **base rate** effect. It governs spam filters, fraud detection, medical tests, guardrails and anomaly alerts: when what you are looking for is rare, even a good detector produces mostly false positives.

Bayes' rule gives the same number directly: `0.90 × 0.01 / (0.90 × 0.01 + 0.05 × 0.99) = 0.154`.

### Simulation

When a probability is hard to derive, simulate: run the experiment many times and count. The estimate improves as trials increase (the law of large numbers). It is also the best way to check a derivation you do not trust.

## Build it from scratch

[probability_basics.py](probability_basics.py), tested in [test_probability_basics.py](test_probability_basics.py).

`marginal` and `conditional` operate on the weather table directly, and `bayes` is the formula:

```python
def bayes(prior, true_positive_rate, false_positive_rate):
    evidence = true_positive_rate * prior + false_positive_rate * (1 - prior)
    return true_positive_rate * prior / evidence
```

The largest piece is `NaiveBayes`, a text classifier that is nothing but Bayes' rule:

```
P(class | words)  ∝  P(class) × P(word₁ | class) × P(word₂ | class) × ...
```

It is "naive" because it assumes words are independent given the class, which is false and works anyway. Two implementation details are worth understanding, because both recur throughout machine learning:

**Work in logarithms.** Multiplying hundreds of probabilities, each below 1, underflows to exactly zero in floating point. Adding their logarithms does not. This is why models work with log-probabilities and why losses are sums of logs.

```python
math.log(count / total) + sum(self._log_word_probability(w, label) for w in words)
```

**Smooth the counts.** If a word never appeared with a class in training, its estimated probability is zero, and one zero wipes out the whole product. Adding 1 to every count gives unseen words a small probability instead:

```python
math.log((counts[word] + 1) / (sum(counts.values()) + len(self.vocabulary)))
```

The test `test_smoothing_keeps_one_unseen_word_from_vetoing_a_class` shows the difference: a message full of spam words plus the single word "meeting", which never appeared in spam, is still classified as spam.

## In production

- Language models output **logits**; softmax turns them into probabilities (lesson 3.6). APIs that expose `logprobs` give you the log-probability of each generated token, useful for confidence estimates and classification.
- Reported model probabilities are often **poorly calibrated**: a stated 90% is not right 90% of the time. Do not treat a model's confidence as a measured probability without checking calibration.
- Naive Bayes is still a strong, instant baseline for text classification. Try it before reaching for a large model.
- Compounding reliability is why agent design emphasizes verification steps, retries and checkpoints, and why reducing the number of steps often helps more than improving any one of them.
- Reason about detectors with **precision** (of what was flagged, how much was real) and **recall** (of what was real, how much was flagged), and always state the base rate.

## Pitfalls

- **Confusing `P(A | B)` with `P(B | A)`.** "Most flagged items are violations" does not follow from "most violations are flagged".
- **Ignoring the base rate.** The worked example above.
- **Assuming independence.** Errors in a pipeline are often correlated: a confusing input makes several steps fail together, so multiplying probabilities can mislead in either direction.
- **Multiplying many probabilities directly.** Underflow. Sum logs.
- **Zero probabilities from unseen events.** Smooth, or one unseen item vetoes everything.
- **Reading a model's confidence as truth.** Calibration is a separate property from accuracy.
- **Too few simulation trials.** Rare events need many trials before the estimate is stable.

## Exercises

See [exercises.md](exercises.md). Solutions: [probability_basics_solutions.py](probability_basics_solutions.py).

## Quiz

1. From the weather table, what is `P(dry and on time)`? `P(on time | dry)`?
2. What does it mean for two events to be independent?
3. A pipeline has 20 independent steps, each 98% reliable. Roughly how often does the whole thing succeed?
4. In Bayes' rule, what are the prior and the posterior?
5. Why do rare events make detectors produce mostly false positives?
6. Why does Naive Bayes add logarithms instead of multiplying probabilities?

<details>
<summary>Answers</summary>

1. 0.60. And 0.60 / 0.70 ≈ 0.86.
2. Knowing one does not change the probability of the other; their joint probability is the product of their individual probabilities.
3. 0.98²⁰ ≈ 0.67, about two times in three.
4. The prior is the probability of the hypothesis before seeing the evidence; the posterior is its probability after.
5. The much larger pool of negatives, even at a low false-positive rate, yields more false alarms than the small pool of positives yields true ones.
6. A product of many small numbers underflows to zero in floating point; a sum of logs stays representable.

</details>

## Interview questions

1. **A test is 99% accurate and the condition affects 1 in 1,000. Someone tests positive. How likely are they to have it?** About 9%: work through Bayes' rule or a table of counts; explain the base rate.
2. **Explain precision and recall, and when each matters more.** Precision when false alarms are costly; recall when misses are; tie both to the base rate.
3. **An agent takes 15 steps, each 97% reliable. What is the end-to-end success rate, and how would you improve it?** About 63%; fewer steps, verification and retry at each step, checkpoints, better per-step reliability.
4. **What is the naive assumption in Naive Bayes, and why does it still work?** Conditional independence of features; classification needs only the right ordering of class scores, not accurate probabilities.
5. **Why do models compute in log-probabilities?** Numerical stability, sums instead of products, and the direct link to the cross-entropy loss.
6. **What does it mean for a model to be calibrated?** Among predictions made with confidence `p`, a fraction `p` are correct; accuracy and calibration are independent properties.
