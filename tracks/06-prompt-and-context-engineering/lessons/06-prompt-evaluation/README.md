# 6.6 Prompt evaluation

**Time:** about 3 hours. **Prerequisites:** 5.12, 6.2, 6.3. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Build and maintain a golden set for a prompt
- Score structured outputs field by field and slice by slice
- Gate prompt changes in CI with a regression check that ignores noise and catches real breakage
- Use a model as a judge for what rules cannot check

## Why it matters

A prompt is code that nobody can read the behaviour of. Two prompts that differ by one sentence can behave very differently, and the difference may show only on a kind of input you did not try. The only defence is an evaluation that runs on every change, as tests do for code.

Lesson 5.12 covered evaluation in general: metrics, intervals, contamination, judges. This lesson applies it to the day-to-day problem: a teammate edits the prompt; should the change ship?

## Concept

### The golden set

A **golden set** is a fixed collection of inputs with expected outputs, versioned alongside the prompt.

- **Real inputs**, or realistic ones, from production where possible.
- **Tags** on every case: type, difficulty, source, the edge case it covers. Averages hide failures that slices reveal.
- **Must-pass cases**: specific inputs that must never break, typically ones that broke before. A prompt change that fixes nothing and breaks one of them does not ship.
- **Enough cases per slice to measure.** Five cases cannot tell 80% from 100%.
- **Grows from failures.** Every production bug becomes a case.

### Score fields, not just the whole answer

For a structured output, a single "correct or not" hides which part broke. Score each field separately, plus "all fields right". A change that leaves category accuracy unchanged and starts inventing order numbers is a serious regression that an overall accuracy number may barely show.

### The regression gate

Compare the candidate prompt with the current baseline on the same cases:

1. **Must-pass cases** that passed before must still pass.
2. **For every metric, overall and on each slice**, a drop larger than a tolerance must be checked with a paired test (McNemar, lesson 5.12). Block it only if the drop is unlikely to be noise.
3. **Report changes** that are within the noise, so a person can look, without blocking on them.

Why both a tolerance and a test: models are noisy. The same prompt run twice at a non-zero temperature, or a prompt with one unrelated word changed, scores differently. A gate that blocks every one-point drop blocks everything; a gate that ignores slices misses real breakage.

### What a judge is for

Rules and exact matching check structured fields. They cannot check whether a reply to a customer is polite, complete and correct. For that, a model can judge against a rubric, used with lesson 5.12's precautions: give it a specific rubric, require a parseable output, never count a missing score as a pass, and calibrate it against human labels before relying on it.

## Build it from scratch

[prompt_eval.py](prompt_eval.py) evaluates three versions of the ticket prompt:

- **v1**: task, definitions, urgency rule, null rule, output format.
- **v2-shorter**: a well-meant tidy-up that drops the sentence telling the model to use null when there is no order number.
- **v3-no-definitions**: another tidy-up that drops the category definitions.

The golden set is 200 tickets, tagged by category, ambiguity and whether an order number is present, with 9 must-pass cases. The model is the course simulator, so **the numbers follow from its documented rules** (`src/aicourse/simllm.py`); the gate logic is what this lesson is about, and it is the same with a real model.

```bash
uv run python tracks/06-prompt-and-context-engineering/lessons/06-prompt-evaluation/prompt_eval.py
```

```
version                   valid   category    urgency   order_id all_fields
v1                       100.0%      96.0%      97.5%      98.5%      92.0%
v2-shorter               100.0%      95.0%      94.5%      84.5%      74.5%
v3-no-definitions        100.0%      81.0%      95.0%      99.5%      76.0%
```

If the team tracked only category accuracy, v2 would look harmless: 96% to 95%. Field by field it is not: order-number accuracy falls 14 points, and every customer whose ticket lacks a number may get one invented.

### The gate

```
gate: v1 -> v2-shorter
FAIL
must-pass cases newly failing: t0070, t0130, t0141
change [all] urgency: 97.5% -> 94.5% (p = 0.21)
REGRESSION [all] order_id: 98.5% -> 84.5% (p = 7.7e-07)
REGRESSION [all] all_fields: 92.0% -> 74.5% (p = 1.1e-05)
...
REGRESSION [no_order_id] order_id: 100.0% -> 66.7% (p = 1.5e-08)
```

```
gate: v1 -> v3-no-definitions
FAIL
must-pass cases newly failing: t0041, t0130, t0160
known failures (failing before and after): t0071
REGRESSION [all] category: 96.0% -> 81.0% (p = 2.8e-06)
REGRESSION [ambiguous] category: 90.9% -> 48.5% (p = 1.9e-06)
...
```

Three things in these reports matter:

- **The slice shows the size of the damage.** Overall, v2 drops order-number accuracy to 84.5%; on tickets that have no order number, the cases the removed rule was for, it drops to 66.7%. Overall, v3 loses 15 points of category accuracy; on ambiguous tickets it loses 42.
- **Noise is reported, not blocked.** v2's urgency fell three points although nothing about urgency changed: the simulator's randomness depends on the whole prompt, as a real model's sampling does. With p = 0.21 the gate lists it as a change and lets it through.
- **Known failures do not block.** The first version of the gate failed every must-pass case that failed in the candidate, including ones that already failed in the baseline, so even comparing v1 with itself failed. A gate must block changes that break things, not changes that leave an existing bug as it was. Those are listed separately as known failures, to be fixed or removed from the must-pass list.

### How noisy is noisy?

From the solutions: v1 run with five different random seeds, nothing else changed.

```
noise floor for v1 over five seeds: {'category': '5.0%', 'urgency': '6.5%', 'order_id': '2.0%', 'all_fields': '5.5%'}
```

With 200 cases, metrics move by up to six points between identical runs. That is why the gate needs the paired test, and why a team that compares single runs by eye will chase noise. Measure your own noise floor before setting a tolerance.

### Judges

`make_judge(llm, rubric)` returns a function that scores a reply from 1 to 5 and returns `None` when the model's verdict cannot be parsed. The tests run it on `MockLLM` with scripted replies.

## In production

- **Run the gate in CI** on every change to a prompt, a model version or the code that builds the prompt. Store the baseline run as an artifact and update it when a change is accepted. Project P09 builds exactly this.
- **Cache model responses** by prompt and input during development, so that re-running the evaluation is fast and free when nothing changed.
- **Keep the golden set out of the prompt.** Examples in the prompt drawn from the golden set inflate the score (contamination, lesson 5.12). Keep examples and test cases separate.
- **Evaluate at the deployed temperature and settings.**
- **Track cost and latency** with quality. A prompt that is 2% better and twice as long may not be worth it (exercise 2).
- **Read the failures** after every significant change. The gate tells you that something broke; the failing cases tell you what.
- **Tools**: promptfoo, Inspect, DeepEval, LangSmith and Langfuse (Track 10) all implement golden sets, scorers and comparisons. The design decisions are this lesson's.

## Pitfalls

- **One overall number.** It hides the slice that broke.
- **No must-pass cases**, so the same bug comes back.
- **Blocking on noise**, until the team learns to ignore the gate.
- **Ignoring slices too small to measure**, or trusting them.
- **Comparing runs at different settings.**
- **A judge nobody has calibrated.**
- **A golden set that never grows.**

## Exercises

See [exercises.md](exercises.md). Solutions: [prompt_eval_solutions.py](prompt_eval_solutions.py).

## Quiz

1. Why score each field of a structured output separately?
2. What is a must-pass case, and when should one block a change?
3. Why does the gate use both a tolerance and a paired test?
4. In the experiment, why did v2's urgency accuracy change although the urgency rule did not?
5. How do you find out how much noise your metrics have?
6. Where should the golden set's cases come from over time?

<details>
<summary>Answers</summary>

1. A change can break one field while the others hold; an overall score can hide it.
2. A specific case that must never fail, usually a past bug. It blocks when it passed in the baseline and fails in the candidate.
3. The tolerance ignores trivial changes; the test separates real drops from noise between runs.
4. Any change to the prompt changes the model's sampling on every case, so scores move a little even on unrelated fields.
5. Run the same prompt several times with different seeds (or at the deployed temperature) and measure the spread.
6. From production failures and user reports, added as new cases, with fixed bugs promoted to must-pass.

</details>

## Interview questions

1. **How would you test prompt changes before deploying them?** A versioned golden set with tags and must-pass cases, per-field and per-slice metrics, a paired comparison with the baseline in CI, and a review of the failures.
2. **A prompt change raises overall accuracy by a point. Ship it?** Check it is beyond the noise floor, that no slice or must-pass case regressed, and the cost and latency impact.
3. **How do you keep an evaluation set useful over time?** Add production failures, retire stale cases, keep coverage per slice, refresh it when the product changes, and keep it separate from prompt examples.
4. **How would you evaluate the free-text replies of a support assistant?** A rubric-based model judge calibrated against human ratings, plus rule checks for facts that must appear, plus sampling for human review.
5. **What should block a deployment?** Newly failing must-pass cases and statistically significant regressions beyond tolerance on any important slice.
6. **Why are slices important for structured extraction?** Errors concentrate in specific situations, such as missing fields or ambiguous inputs, which are a small share of the overall set.
