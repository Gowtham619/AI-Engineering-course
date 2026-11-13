# Exercises: 3.5 Probability basics

Solutions are in [probability_basics_solutions.py](probability_basics_solutions.py).

## 1. Monty Hall

A prize is behind one of three doors. You pick one. The host, who knows where the prize is, opens a different door that has no prize, and offers you the chance to switch to the remaining door. Should you?

Do not derive it. Write `monty_hall(switch, trials)` that simulates the game and returns the win rate, and run it both ways. Then explain the result.

<details>
<summary>Answer</summary>

Switching wins about two times in three. Your first pick is right one time in three. In the other two cases the host has no choice about which door to open, and the door he leaves closed is the prize. His action carries information because he is not opening a door at random.

</details>

## 2. Evidence accumulates

Using the lesson's base-rate example (prior 1%, true-positive rate 90%, false-positive rate 5%), write `repeated_tests(prior, tpr, fpr, positives)` returning the belief after several independent positive results. After each result, the posterior becomes the new prior. How many positives does it take to pass 95%? What assumption makes this valid, and when would it fail for an LLM-based classifier run several times on the same input?

<details>
<summary>Answer</summary>

Three: about 15%, 77%, then 98%. It assumes the tests are independent given the truth. Running the same model on the same input several times is far from independent: it tends to make the same mistake each time, so repeated agreement is much weaker evidence than the calculation suggests. Independent evidence needs a different model, different information, or a different method.

</details>

## 3. Compounding reliability

Write `pipeline_success(step_success, steps)`. Fill in the table:

| Per-step success | 5 steps | 10 steps | 50 steps |
|---|---|---|---|
| 90% | | | |
| 95% | | | |
| 99% | | | |
| 99.9% | | | |

What per-step reliability does a 50-step task need to succeed 90% of the time?

<details>
<summary>Answer</summary>

90%: 59%, 35%, 0.5%. 95%: 77%, 60%, 7.7%. 99%: 95%, 90%, 60.5%. 99.9%: 99.5%, 99.0%, 95.1%. For 90% over 50 steps you need `0.9^(1/50)` ≈ 99.8% per step.

</details>

## 4. The cost of retries

A model call succeeds with probability `p` and you retry until it does.

1. Write `expected_attempts(success)`. For `p = 0.8`?
2. Write `expected_cost(success, cost_per_attempt, max_attempts)` for a retry loop with a cap. Attempt `k` happens only if the first `k − 1` all failed.
3. With `p = 0.8` and a cap of 3, what fraction of requests still fail?

<details>
<summary>Answer</summary>

1. `1 / p`, so 1.25 attempts on average.
2. See the solution: a sum of `cost × (1 − p)^(k−1)`.
3. `0.2³ = 0.8%`. Three attempts turn a 20% failure rate into under 1%, at 24% extra cost on average, if failures are independent.

</details>

## 5. At least once

Write `at_least_one(p, n)`: the probability that an event of probability `p` occurs at least once in `n` independent tries. A guardrail lets a harmful output through 1 time in 100. Over 100 requests, how likely is at least one failure? Over 1,000?

<details>
<summary>Answer</summary>

63% over 100 requests and 99.996% over 1,000. At scale, anything that can happen will. This is why "it failed only once in testing" is not reassuring for a system that serves many requests.

</details>

## 6. Train and inspect a classifier

Using the lesson's `NaiveBayes`, train on ten short messages of your own in two classes. For a test message, print each class's log score and the per-word contributions. Which words drive the decision? Remove the smoothing (change `+ 1` to `+ 0` and guard the `log(0)`) and find a message that the unsmoothed classifier gets wrong.
