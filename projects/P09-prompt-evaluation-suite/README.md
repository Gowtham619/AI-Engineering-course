# P09 Prompt evaluation suite

**Track:** 6. **Time:** 10-15 hours. **Prerequisites:** lessons 5.12, 6.3, 6.6, 6.8. **Needs:** nothing beyond the base install; a real model only for the stretch goal.

## What you build

The evaluation suite a team puts in front of a production prompt, so that a change which lowers quality cannot be merged:

```
$ python p09_evalsuite.py run --prompt prompts/ticket_v2_cleanup.txt --out runs/v2.json
ticket_v2_cleanup.txt: valid 100.0%, category 97.5%, urgency 77.1%, order_id 88.3%, all_fields 65.8%; 315 model calls

$ python p09_evalsuite.py gate --baseline baseline.json --candidate runs/v2.json
FAIL
  FAIL  must-pass case t0168: right on 100% of samples before, 20% now (expected {...})
  FAIL  [all] all_fields: 92.5% -> 65.8% (p = 6.2e-12)
  FAIL  [no_order_id] order_id: 100.0% -> 72.9% (p = 3e-08)
  ...
$ echo $?
1
```

The prompt extracts a category, an urgency and an order number from support tickets (`aicourse.tickets`), as in lessons 6.2 to 6.8. The suite has:

- a **golden set**, versioned in the repository;
- **per-field and per-slice scoring**, and **must-pass cases**;
- a **regression gate** that fails real regressions and passes harmless changes;
- a **response cache**, so an unchanged prompt costs nothing to re-evaluate;
- a **judge** for what rules cannot check, used only once it is calibrated;
- a **CI job** that runs the gate on every pull request touching the prompt.

## Requirements

### Golden set

1. At least 200 cases, saved as JSONL and committed. Each case has an ID, the input, the expected fields, tags, and a must-pass flag.
2. Tags that support slices: category, ambiguous or clear, order number present or not, urgency.
3. About 10% of cases marked must-pass.

### Running

4. A `run` command that evaluates a prompt file on the golden set and writes a run file: per-case outputs, per-field scores, tokens per case.
5. Strict parsing: exactly the three keys, labels from the closed set, an order number matching `A` and four digits, or null.
6. An on-disk cache keyed by model, prompt, input and repeat number. A second run of an unchanged prompt makes no model calls.
7. Must-pass cases sampled several times, with the share of samples right recorded. One sample of a non-deterministic model is not a verdict.

### The gate

8. A `gate` command comparing a candidate run with the committed baseline, exiting with 1 on failure.
9. It fails when a must-pass case that was right on every baseline sample is wrong on most candidate samples. Must-pass cases that are unstable in the baseline are reported, not blocking.
10. It fails when a metric, overall or on a slice with enough cases, drops by more than a tolerance **and** the drop survives a paired test corrected for the number of comparisons.
11. It fails when cost per case rises by more than 25% without a significant quality gain.
12. It reports changes within the noise without failing on them.

### Judge

13. A model-judge function with a parseable verdict that never counts a missing verdict as a pass.
14. A calibration step: Cohen's kappa against labelled cases, with the judge trusted only above a threshold you choose and justify.

### CI and tests

15. A test that runs the current prompt and asserts that it passes the gate against the committed baseline. This is the test that fails the build.
16. Tests for parsing, caching, the gate's decisions (identical runs pass, a harmful change fails, a harmless change passes), the cost rule, calibration and the command-line exit codes.
17. An example CI workflow.

## Getting started

Copy [starter/p09_evalsuite_starter.py](starter/p09_evalsuite_starter.py) into your repository as `p09_evalsuite.py`. Write a first prompt into `prompts/`, using lesson 6.2's patterns.

Suggested order:

1. The golden set and strict parsing. Read twenty cases.
2. `run` without the cache. Check the per-field numbers by hand on five cases.
3. The cache. Prove that a second run makes no calls.
4. A first gate: must-pass cases and a simple threshold per metric.
5. Write two candidate prompts: one harmful (remove a rule), one harmless (reword a sentence). Run the gate on both. Expect the harmless one to fail, and find out why.
6. Fix it: repeated samples for must-pass cases, a paired test, and a correction for many comparisons.
7. The cost rule, the judge and calibration, the CI test and workflow.

Questions to answer in your README:

- How noisy are your metrics? Run the same prompt with several seeds and report the spread.
- How many comparisons does your gate make, and what false-alarm rate would it have without a correction?
- Which must-pass cases are unstable in your baseline, and what will you do about them?
- What size of regression can your golden set reliably detect?
- What would you change before pointing this suite at a real model that costs money?

## Done when

- The gate passes the baseline against itself and a harmless rewording, and fails a harmful change, with readable reasons.
- The CI test fails when the prompt file is made worse and passes when it is restored. Show both.
- Re-running an unchanged prompt makes no model calls.
- Tests pass offline.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Golden set | Tagged, committed, with must-pass cases | Coverage report per slice; cases from real failures |
| Scoring | Per field and per slice | Interval on every reported number |
| Gate | Blocks the harmful change, passes the harmless one | Holm or similar correction, with the false-alarm rate measured |
| Must-pass | Sampled several times | Unstable cases reported and explained |
| Cost | Tokens per case tracked | Cost rule in the gate |
| Judge | Parseable, never guesses | Calibrated with kappa, threshold justified |
| CI | A failing test on a bad prompt | Workflow with caching and secrets handled |

## Stretch goals

- **A real model.** With the user's agreement to the cost, set `AICOURSE_LLM=claude`, measure the noise floor, re-create the baseline, and run the three prompts. Estimate the monthly cost of running the gate on every pull request.
- **Structured outputs.** Use `output_config.format` (lesson 6.3) and compare validity and cost.
- **A judged field.** Add a free-text reply to the task and gate on calibrated judge scores.
- **A dashboard.** Plot every metric for every merged prompt version over time.
- **Adversarial slice.** Add lesson 6.8's injected and leading inputs as gated slices.

## Reference solution

[solution/p09_evalsuite.py](solution/p09_evalsuite.py), tested by [solution/test_p09_evalsuite.py](solution/test_p09_evalsuite.py), with three prompts in [solution/prompts/](solution/prompts/), the committed [golden set](solution/golden.jsonl) and [baseline](solution/baseline.json), and [an example workflow](solution/ci-example.yml). Open it after yours meets the bar. The model is the course simulator, so the numbers below follow from its documented rules (`src/aicourse/simllm.py`).

| Prompt | all fields | urgency | order_id | Gate |
|---|---|---|---|---|
| v1, the baseline | 92.5% | 97.5% | 98.8% | pass |
| v2, a "cleanup" that drops the urgency and null rules | 65.8% | 77.1% | 88.3% | **fail** |
| v3, one phrase reworded | 88.8% | 93.8% | 98.8% | pass |

### How the gate got there

The first version of the gate failed v3, the harmless rewording, for two reasons. Both are worth knowing before you build a gate of your own.

**Single samples of must-pass cases.** One must-pass case failed v3 because of the model's sampling noise: on a re-run it passed. Under a non-deterministic model, any single sample of any case can fail. Sampling each must-pass case three times and taking a majority was not enough either: with each sample fully right about 92% of the time, losing the vote by chance is about 2% per case, which across 20 cases fails a harmless change about a third of the time. The final rule samples five times, guards only cases that were right on all five baseline samples, and blocks only when the candidate is right on two or fewer. A case the change genuinely breaks still fails. With twelve stable must-pass cases, this leaves about a 5% chance that noise alone fails a build: low enough to investigate every failure, not zero. Eight of the twenty must-pass cases turned out to be unstable in the baseline: right on only 60% to 80% of samples. They cannot guard anything until the prompt handles them reliably, and the gate now says so.

**Many comparisons.** The gate tests five metrics on four slices: twenty comparisons. At a threshold of 0.05 each, chance alone produces a significant-looking drop about two times in three. v3's urgency on the high-urgency slice fell from a lucky 100% to an unlucky 88% (p = 0.004). With the Holm-Bonferroni correction, which tightens the threshold for each comparison according to how many are made, that drop is reported as a note and does not fail the build. v2's drops, with p-values below 1e-5, still fail it.

Check that your CI test can fail: the reference was checked by replacing the current prompt with v2, watching the test fail with the gate's report, and restoring it.
