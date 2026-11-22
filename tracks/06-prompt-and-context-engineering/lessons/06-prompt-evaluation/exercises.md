# Exercises: 6.6 Prompt evaluation

Solutions are in [prompt_eval_solutions.py](prompt_eval_solutions.py).

## 0. By hand

A golden set has 400 cases, of which 40 are "no order number". A change leaves overall order-ID accuracy at 97% (from 99%) and drops it from 100% to 80% on the 40 cases.

1. How many cases changed outcome?
2. Is the overall drop beyond a 2-point tolerance? Is the slice drop?
3. What would you check before blocking the change?

<details>
<summary>Answers</summary>

1. About 8, all in the slice (20% of 40).
2. Overall it is 2 points, exactly at the tolerance; on the slice it is 20 points.
3. Whether the 8 newly failing cases share a cause (they do: missing order numbers), a paired test on the slice (8 changes in one direction gives p near 0.008), and whether any must-pass case is among them.

</details>

## 1. The noise floor

Write `noise_floor(system, cases, seeds)`: run the same prompt with several seeds and report the spread of each metric. Set the gate's tolerance from it. What does the result say about comparing two single runs by eye?

<details>
<summary>Answer</summary>

On 200 cases the spread over five seeds reaches 6.5 points on urgency and 5.5 on all fields. Two runs of the same prompt can differ by more than many real improvements. Eyeballing single runs will find "improvements" and "regressions" that are not there.

</details>

## 2. Cost in the gate

Write `cost_per_case(system, cases, llm)` from the reply's token counts. Add a rule to `regression_gate`: fail if the candidate costs more than 25% more per case without a significant quality gain. Which of the three versions is cheapest, and is it the best?

## 3. Coverage

Write `coverage(cases, minimum)`, listing tags with too few cases to measure. Run it on a 40-case golden set. How would you fix the gaps without collecting new data?

## 4. Grow the set from failures

Write `add_failures(cases, run, limit)`, promoting failing cases to must-pass. Why promote only after the bug is fixed?

<details>
<summary>Answer</summary>

A must-pass case that fails in the baseline is a known failure: the gate reports it but cannot block on it, because nothing was broken by the change being tested. Promote it once the fix is in, so that it protects the fix from then on.

</details>

## 5. Ship or not

Write a prompt v4 that you believe improves on v1. Run the gate. Then run it again with five different seeds. Does your improvement survive? Write up the decision as you would in a pull request.

## 6. Stretch: a judged field

Add a `reply` field to the task: a one-sentence response to the customer. Score it with `make_judge` using `MockLLM` scripted scores, and decide how a judge score should enter the gate (a mean? a share above 3? a slice?).
