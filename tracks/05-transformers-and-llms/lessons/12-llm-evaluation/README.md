# 5.12 LLM evaluation

**Time:** about 4 hours. **Prerequisites:** 3.9, 5.6. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Build a task-specific evaluation set and a harness that runs it
- Choose a metric, and know what each one hides
- Put an interval on every score and tell a real improvement from noise
- Detect test-set contamination
- Use a model as a judge without being misled by it

## Why it matters

Every decision in this track ended in a measurement: does the fine-tune beat the prompt, does the small model match the large one, did preference tuning help. And three times the obvious number misled: loss hid behaviour in lessons 5.3, 5.4 and 5.9. Evaluation is how you know whether any change to an AI system made it better. Without it, prompt edits, model upgrades and fine-tunes are guesses.

It is also the most underbuilt part of most AI products. Teams ship on a handful of examples they tried by hand, or on a public benchmark score that says little about their task. The engineer who can build a small, honest evaluation, and say how much to trust it, is the one whose decisions hold up. Track 10 builds evaluation into production systems; this lesson lays the foundations.

## Concept

### Public benchmarks and their limits

Benchmarks are shared test sets: multiple-choice knowledge tests, grade-school maths, coding problems graded by unit tests, human-preference arenas where people compare two anonymous models. They are useful for a coarse picture of what models can do. As evidence for *your* decision they have well-known failure modes:

- **Contamination.** Benchmark questions are on the web, and the web is training data. A model may have seen the test.
- **Saturation.** When top models all score above 90%, the remaining differences are mostly noise and label errors.
- **Mismatch.** A benchmark of exam questions says little about summarizing your support tickets.
- **Reporting choices.** Prompt format, number of examples shown, sampling settings and answer parsing change scores by several points. Two published numbers are often not comparable.
- **Optimization pressure.** Once a number is a target, it stops measuring what it was meant to (Goodhart's law).

Use benchmarks to shortlist models. Decide with your own evaluation.

### A task-specific evaluation

The core is simple:

1. **Cases**: inputs from your real traffic, each with an expected answer or a way to check one. Tag each case with its type, difficulty, source, so you can look at slices.
2. **A harness** that runs the system on every case and stores every output.
3. **Metrics** that turn outputs into scores.
4. **A report**: overall scores with intervals, scores by slice, and the failures themselves.

Fifty well-chosen cases beat none, and two hundred beat fifty. Include the hard and rare cases on purpose: a set drawn only from typical traffic will not notice when a rare but important case breaks. Keep a held-out portion that nobody tunes prompts against.

### Choosing a metric

For answers with a reference:

| Metric | Counts as right | Hides |
|---|---|---|
| **Exact match** (after normalizing case, punctuation, articles) | The same string | Correct answers worded differently |
| **Token F1** | Partial credit for shared words | Whether the extra words are wrong |
| **Contains the answer** | The reference appears in the output | Wrong answers that also mention it |
| **Programmatic check** | Passes a test: parses, runs, matches a schema, calls the right tool | Anything the check does not test |
| **Model as judge** | A model says it is right | The judge's own errors and biases |

Prefer checks that run code over checks that read prose. When the answer is structured (a number, a label, JSON, code that has tests), check it exactly. Use a judge for what cannot be checked mechanically, and validate the judge.

### Every score needs an interval

A score on `n` cases is an estimate. Lesson 3.9's rule of thumb: the 95% interval for an accuracy `p` is about `± 1.96 × sqrt(p(1-p)/n)`. At 80% accuracy:

| Cases | Interval |
|---|---|
| 100 | ± 8 points |
| 246 | ± 5 points |
| 683 | ± 3 points |
| 6,147 | ± 1 point |

Halving the interval needs four times the cases. This lesson uses the **Wilson interval**, which behaves better near 0% and 100%: a perfect score on 100 cases still has an interval reaching down to about 96%.

### Comparing two systems

The question is rarely "how good is A?" It is "is B better than A?" Run both on the **same** cases and compare case by case. Many cases are easy for both or hard for both; those say nothing about the difference. Only the cases where the systems disagree carry information. **McNemar's test** uses exactly those: if B wins on 30 disagreements and A on 10, is that more than chance? A paired bootstrap of the per-case difference gives an interval for the size of the gain.

Pairing is much more sensitive than comparing two separate intervals, and even so, small differences need many cases. The experiment below quantifies that.

### Contamination

If test cases appear in training data, the score measures memory. To check, look for long shared word sequences between each test case and the training text (or whatever you can see of it). The choice of length matters:

- Too short, and common phrases and templates match by chance: false alarms.
- Too long, and short test cases have no sequence that long to match: missed leaks.

For models whose training data you cannot see, compare scores on cases written before and after the model's training cutoff, or rewrite cases and see whether the score drops.

### A model as judge

For open-ended outputs, a strong model can grade answers against a rubric or a reference, or choose the better of two. It is cheap and scales. It also has documented biases:

- **Position bias**: preferring whichever answer comes first (or second).
- **Length bias**: preferring longer answers.
- **Self-preference**: preferring answers in its own style.
- **Leniency**: passing answers that sound right.

Treat a judge like any other measurement instrument. Calibrate it against people:

1. Have people label a few hundred outputs.
2. Run the judge on the same outputs.
3. Report agreement with **Cohen's kappa**, which corrects for agreement by chance. Raw agreement flatters: if 90% of answers are correct, a judge that always says "correct" agrees 90% of the time and has a kappa of zero.
4. For pairwise judging, run each pair in both orders and count how often the verdict flips.

Then improve the judge: give it a reference answer, a specific rubric, and an output format that can be parsed; ask for one criterion at a time; randomize or swap order. Never let a parse failure silently become a pass or a fail.

## Build it from scratch

[eval_harness.py](eval_harness.py) is a complete small harness. The systems it tests are simple functions whose behaviour is known exactly, so every number the harness reports can be checked against the truth.

```python
def run_eval(name, system, cases, metrics=METRICS):
    predictions = {}
    for case in cases:
        try:
            predictions[case.id] = system(case.question)
        except Exception:
            predictions[case.id] = ""        # a crash is a wrong answer, not a reason to drop the case
    scores = {m: {c.id: fn(predictions[c.id], c.answer) for c in cases} for m, fn in metrics.items()}
    return Report(name, predictions, scores, {c.id: c.tags for c in cases})
```

The cases are 300 reading-comprehension questions about generated stories, tagged *who*, *what* and *where*. Three systems:

- **careful**: one-word answers; always right on *who* and *what*; on *where* it confuses the place with the animal a quarter of the time.
- **chatty**: knows exactly what *careful* knows and answers in a sentence: "Based on the story, the answer is mia."
- **weak**: always names the character, whatever the question.

```bash
uv run python tracks/05-transformers-and-llms/lessons/12-llm-evaluation/eval_harness.py
```

### Metrics disagree

```
system       exact      f1  contains   exact by question type
careful      94.0%   94.0%     94.0%   who 100%  what 100%  where 81%
chatty        0.0%   26.9%     94.0%   who 0%  what 0%  where 0%
weak         35.0%   35.0%     35.0%   who 100%  what 0%  where 0%
careful exact match 94.0%, 95% interval 90.7% to 96.2%
```

*careful* and *chatty* have identical knowledge. Exact match scores them 94% and 0%. F1 gives *chatty* 27%. Only "contains" sees that they are the same. A metric that does not match how answers are actually written measures formatting, not correctness. The opposite risk is real too: "contains" would pass "it is not mia" as an answer of "mia".

The slices show what the averages hide. *careful* is perfect on two kinds of question and 81% on the third. *weak* scores 35% overall, a number that sounds like weak general ability; the slices show it is perfect on one kind of question and useless on the rest.

### Small differences need many cases

Two systems whose true accuracies are 80% and 83%, evaluated on 200 shared questions, repeated 1,000 times:

```
the better system scored lower 2.3% of the time; a significant difference was found 30.4% of the time
```

On 200 cases, a real three-point improvement is detected less than a third of the time. From the solutions, the detection rate as the set grows:

```
    200 cases: 32%
    500 cases: 73%
   1000 cases: 98%
   2000 cases: 100%
```

If your set has 200 cases, a three-point gain is usually invisible, and a three-point "gain" you do see is often noise. Know the size of difference your set can detect before you run the comparison.

A large difference is easy:

```
careful minus weak: +59.0% (95% interval +53.3% to +64.7%), McNemar p = 1e-53
```

### Contamination

Sixty of the 300 questions were leaked into a training text together with 500 other stories. The detector flags a case when half of its *n*-word sequences appear in the training text:

```
   8-word overlap: flags 120, of which leaked 60, false alarms 60
  13-word overlap: flags  60, of which leaked 60, false alarms 0
  20-word overlap: flags  23, of which leaked 23, false alarms 0
memorizer: exact 46.0% on all cases, 32.5% on the clean ones
```

With 8 words, the templated stories share phrases by chance and half the flags are false. With 20 words, questions shorter than 20 words cannot be matched and most leaks are missed. Thirteen works for this data. Real text is less repetitive than these stories, and published contamination checks use similar lengths, but the trade-off is the same: check your detector on cases you know were leaked.

The memorizer, a system that recalls leaked answers and otherwise behaves like *weak*, scores 46% overall and 32.5% on the clean cases. Report the clean number.

### The judge

```
a judge that agrees with people 94% of the time has kappa 0.62
pairwise judge, careful vs chatty (equally correct): picks chatty 86% of the time; same choice after swapping order 80%
on identical-length answers, same choice after swapping: 41%
```

- 94% raw agreement sounds excellent. Kappa 0.62 says it is moderate: because most answers are correct, much of the agreement would happen by chance.
- The simulated pairwise judge prefers *chatty* 86% of the time although both answers are equally correct. It is rewarding length.
- When the two answers have the same length, the judge's choice survives swapping the order only 41% of the time. It is choosing by position. Swapping the order is a cheap test you should always run.

`llm_judge` shows the mechanics with a real model interface: a prompt with the question, the reference and the answer; a required output line; and a parser that returns `None` when the verdict is missing. The tests run it on `MockLLM` with scripted replies, including one that does not follow the format and one call that fails.

## In production

- **Build the eval before the feature.** Fifty cases from real or realistic inputs, with expected outputs, written before the first prompt. Add every bug you fix as a case.
- **Run it on every change**: prompt, model, retrieval settings, tools. Track 10 puts it in CI.
- **Tools.** Open-source frameworks such as `promptfoo`, `inspect`, DeepEval and Ragas, and observability platforms such as LangSmith and Langfuse (Track 10), store cases, run them, and keep history. The concepts are this lesson's.
- **Report intervals and slices**, not a single number.
- **Pin everything**: model version, prompt, sampling settings, parser. A score without its settings cannot be reproduced.
- **Review failures by hand.** Read twenty failures on every significant change. Metrics tell you how often; failures tell you why.
- **Online signals complement offline evals**: user ratings, edits, retries, escalations to a person. They measure the real distribution and arrive late and noisy.
- **Keep the judge honest**: re-check it against human labels when you change it or its underlying model.

## Pitfalls

- **Evaluating on the examples you tuned the prompt with.**
- **A single average** that hides a broken slice.
- **No interval**, and declaring a winner on a difference smaller than the noise.
- **Exact match on free-text answers**, or lenient matching on answers where wording matters.
- **Dropping cases that errored.** A timeout is a failure.
- **Trusting a judge you have not calibrated**, or reporting its raw agreement instead of kappa.
- **Testing on public benchmark questions** a model may have memorized.
- **Changing two things at once** and attributing the result to one.

## Exercises

See [exercises.md](exercises.md). Solutions: [eval_harness_solutions.py](eval_harness_solutions.py).

## Quiz

1. Why can exact match give 0% to a system that answers every question correctly?
2. Roughly how many cases do you need for an interval of ±3 points at 80% accuracy?
3. Why compare two systems on the same cases, and which cases carry the information?
4. What goes wrong with a contamination check that uses short word sequences? Long ones?
5. Why is Cohen's kappa more informative than raw agreement?
6. How do you test a pairwise judge for position bias?

<details>
<summary>Answers</summary>

1. The answers are correct but worded differently from the reference, for example in a full sentence.
2. About 680: `1.96² × 0.8 × 0.2 / 0.03²`.
3. Pairing removes the variation from case difficulty. Only cases where the systems disagree say anything about which is better.
4. Short sequences match common phrases by chance and raise false alarms. Long ones cannot match short cases and miss leaks.
5. It subtracts the agreement two raters would reach by chance, which is high when one label dominates.
6. Run every pair in both orders and measure how often the verdict changes.

</details>

## Interview questions

1. **How would you evaluate a new LLM feature before launch?** Collect realistic cases including hard and rare ones, define programmatic checks where possible and a calibrated judge elsewhere, run baseline and candidate on the same cases, report intervals and slices, read failures, and set a launch bar in advance.
2. **A prompt change raised accuracy from 82% to 85% on 150 cases. Ship it?** Not on that evidence alone: the interval on each is about ±6 points; run a paired test, examine the cases that changed, and grow the set if the decision matters.
3. **How do you know whether a model's benchmark score is inflated by contamination?** Look for long overlaps with available training data, compare performance on cases created after the training cutoff, and test on rewritten variants.
4. **What are the risks of using an LLM as a judge, and how do you mitigate them?** Position, length and self-preference biases and leniency; mitigate with references and rubrics, order swapping, structured parsable output, and calibration against human labels with kappa.
5. **Your eval passes but users complain. What happened?** The eval set does not represent real traffic or the metric does not capture what users care about; sample real failing interactions into the set and revisit the metric.
6. **Which metric would you use for a SQL-generation feature?** Execute the generated query and the reference on a test database and compare results; string match on SQL is misleading.
