# 6.7 Prompt optimization

**Time:** about 3 hours. **Prerequisites:** 6.2, 6.6. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Treat prompt improvement as a search over configurations, scored on held-out data
- Run random, greedy and example-selection searches, and count what they cost
- Recognise overfitting to a development set, and avoid it
- Explain what automated optimizers such as DSPy do

## Why it matters

Hand-editing a prompt, trying it on a few inputs and keeping what looks better is how most prompts get written, and it works up to a point. Past that point it becomes guesswork, and guesswork tuned on the same few inputs again and again produces a prompt that is excellent on those inputs and ordinary everywhere else.

Systematic optimization replaces the guesswork with a loop that machine learning has used for decades: define what can change, define a score, search, and judge the result on data the search never saw. Automated tools do this for prompts. Knowing the loop lets you use them well, and tells you when their reported gains are real.

## Concept

### Three data sets

| Set | Used for | Rule |
|---|---|---|
| **Training** | A pool of examples the prompt may show | Can appear in the prompt |
| **Development** | Scoring candidates during the search | Never in the prompt; looked at many times |
| **Test** | One final measurement of the chosen prompt | Looked at once, at the end |

The development score of the winning prompt is always optimistic: it is the best of many tries on the same cases, so some of its advantage is luck. Only the test score is an honest estimate. If you tune against the test set, you no longer have one.

### The search space

Describe a prompt as a configuration of choices: which instructions to include, which wording, which examples and how many, which output format. A search then explores configurations instead of free text.

### Optimizers

- **Random search**: sample configurations, keep the best. Simple, a fair baseline, often surprisingly good.
- **Greedy (coordinate) search**: from the current prompt, try each single change; keep the best improvement; repeat until no change helps. Every change it keeps has a measured reason.
- **Example selection**: add examples one at a time, keeping the one that raises the development score most. This is the core of "few-shot optimizers".
- **Model-proposed changes**: ask a strong model to read failures and rewrite the instructions, then score the rewrite. Tools such as DSPy (its MIPRO and GEPA optimizers) and TextGrad combine this with search.

### DSPy in one paragraph

DSPy treats a model call as a *module* with a typed *signature* ("ticket -> category, urgency, order_id"), composes modules into programs, and *compiles* a program against a metric and a training set: an optimizer chooses instructions and few-shot demonstrations for each module by search. The ideas are this lesson's: a search space, a metric, a development set, a budget. Its value is doing them consistently for programs with many calls.

### Cost

Each candidate scored on 100 cases is 100 model calls. A search over dozens of candidates costs thousands. Ways to spend less: cache identical calls, score candidates on a small sample first and drop the weak ones early (successive halving), and stop when gains fall within the noise.

## Build it from scratch

[optimizer.py](optimizer.py) searches over four optional parts (definitions, urgency rule, null rule, role), a switch for "only JSON", and up to four examples from the training set. The score is the share of tickets with every field right. 200 training, 100 development and 300 test tickets. The model is the course simulator, so **the numbers follow from its documented rules**; the method and the pitfalls are what carry over.

```bash
uv run python tracks/06-prompt-and-context-engineering/lessons/07-prompt-optimization/optimizer.py
```

```
method                                dev   test  model calls   prompt
starting prompt (task only)         27.0%  25.7%            0   0 examples
written by hand, from lesson 6.2    88.0%  90.3%            0   definitions, null_rule, urgency_rule, only_json, 0 examples
random search, 12 trials            90.0%  89.0%        1,100   definitions, urgency_rule, only_json, 4 examples
greedy search                       88.0%  90.3%        1,900   definitions, null_rule, urgency_rule, only_json, 0 examples
greedy, then example selection      96.0%  90.7%        5,500   definitions, null_rule, urgency_rule, only_json, 2 examples
```

- **Greedy search finds the hand-written prompt**: the same four choices lesson 6.2 arrived at by reasoning about each gap, found here by measurement, for 1,900 calls. When you understand the task, careful hand-writing gets you most of the way; search confirms it and finds what you missed.
- **Random search** with 12 trials is close on the test set, but its winner leaves out the null rule. That gap is visible in the configuration and was invisible in its score.
- **Example selection raises the development score by 8 points and the test score by 0.4.** The examples it chose fit the 100 development tickets, not tickets in general. 3,600 extra calls bought nothing that holds up.

### A small development set

The same greedy search plus example selection, scored on fewer development tickets:

```
   10 dev tickets: dev 100.0%, test 63.0%   null_rule, role, only_json, 0 examples
   25 dev tickets: dev 96.0%, test 91.3%   definitions, urgency_rule, only_json, 1 examples
  100 dev tickets: dev 96.0%, test 90.7%   definitions, null_rule, urgency_rule, only_json, 2 examples
```

With 10 development tickets the search reached a perfect score and a prompt without definitions that scores 63% on the test set. Ten tickets happened to contain no ambiguous cases the definitions would fix. A perfect development score on a small set is a warning, not a result.

### Spending less, checking honestly

From the solutions:

```
exhaustive over 32 prompts: 3,200 calls -> definitions, null_rule, urgency_rule, only_json, 0 examples
successive halving:              1,480 calls -> definitions, null_rule, role, urgency_rule, only_json, 0 examples

searched on 50 dev tickets: 98.0% there, 96.0% on the other 50, 87.0% on test
```

Successive halving found an equally good prompt for under half the calls. And a prompt searched on 50 development tickets scored 98% on them, 96% on 50 development tickets it never used, and 87% on the test set. Each step further from the data the search optimized on gives a lower and more honest number.

The solutions also search output wordings: "Return JSON." scores 0%, because it names no keys (lesson 6.3). Wording is part of the search space, and small wordings can matter more than whole sections.

## In production

- **Write the first version by hand** with the patterns of lesson 6.2. Search improves good prompts; it rarely rescues bad ones.
- **Keep a test set the search never sees**, and report its number.
- **Make the development set large and representative**: enough cases in every slice that matters.
- **Budget the search** in calls and money before starting, and cache everything.
- **Prefer changes you can explain.** A prompt full of examples chosen because they nudged a development score is fragile when the model or the input distribution changes.
- **DSPy** is worth considering for programs with several model calls and a clear metric; check that its reported improvement holds on your test set.
- **Re-optimize when the model changes.** Optimized prompts transfer imperfectly between models.

## Pitfalls

- **Tuning on the test set.**
- **A tiny development set**, and a perfect score on it.
- **Reporting the development score** of the winning prompt as its accuracy.
- **Ignoring the cost** of the search itself.
- **Optimizing an average** while a slice regresses (lesson 6.6). Run the regression gate on the winner.
- **Examples selected for the score** rather than for coverage.

## Exercises

See [exercises.md](exercises.md). Solutions: [optimizer_solutions.py](optimizer_solutions.py).

## Quiz

1. Why is the winning prompt's development score optimistic?
2. What is each of the three data sets for?
3. What does greedy coordinate search do, and what is its advantage?
4. In the experiment, why did example selection raise the development score so much more than the test score?
5. What does successive halving save, and how?
6. What does DSPy optimize?

<details>
<summary>Answers</summary>

1. It is the best of many tries on the same cases, so part of its lead is chance that favours those cases.
2. Training: examples for the prompt. Development: scoring candidates during the search. Test: one honest final measurement.
3. It tries every single change from the current prompt and keeps the best improvement, repeating until nothing helps; each kept change has a measured reason.
4. The examples were chosen for how they affected those specific development tickets; the effect did not generalize.
5. Model calls: it scores all candidates on a small sample, discards the weaker half, and spends more cases only on the survivors.
6. The instructions and few-shot demonstrations of each module of a program, by searching against a metric on training data.

</details>

## Interview questions

1. **How would you improve a prompt systematically?** Golden set split into development and test; parameterize the prompt; search one change at a time with a budget; keep explainable changes; confirm on the test set and the regression gate.
2. **Your optimized prompt scores 98% in development and 85% in production. Why?** Overfitting to a small or unrepresentative development set, and distribution shift between the set and production traffic.
3. **What is DSPy?** A framework that expresses LLM pipelines as modules with signatures and optimizes their prompts and demonstrations against a metric.
4. **How do you keep the cost of prompt optimization down?** Caching, small samples with successive halving, a fixed budget, and stopping when gains are within the noise floor.
5. **When is automated optimization not worth it?** Small, simple tasks where a careful hand-written prompt already meets the bar, or when no reliable metric exists.
6. **How do you choose few-shot examples?** For coverage of categories and hard cases first; if optimizing, verify the gain on held-out data.
