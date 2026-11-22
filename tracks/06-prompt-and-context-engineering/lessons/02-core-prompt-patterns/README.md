# 6.2 Core prompt patterns

**Time:** about 3 hours. **Prerequisites:** 6.1, 5.12. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Write a prompt from its standard parts: task, definitions, rules, examples, delimited input, output format
- Choose examples that help instead of hurt
- Measure each part's contribution instead of guessing
- Spot common prompt faults with a linter

## Why it matters

A prompt is a specification. Most disappointing model output comes from prompts that leave the task underspecified: categories never defined, output format left to the model, edge cases never mentioned. The model fills the gaps with plausible guesses, and plausible guesses are what an unhappy user calls hallucination.

The patterns in this lesson are the ones that matter in practice. None of them is a trick. Each closes a specific gap, and each can be measured. The habit to build is changing one thing at a time and measuring it on many inputs, because a prompt that looks better on the three examples you tried is not evidence.

## Concept

### The parts of a prompt

| Part | Closes the gap | Example |
|---|---|---|
| **Task** | What to do | "Classify the support ticket into one of: billing, technical, account, shipping, refund." |
| **Definitions** | What the words mean | "refund: the customer asks for their money back, whatever the cause" |
| **Rules** | What to do in the edge cases | "If the ticket has no order number, set order_id to null. Never invent one." |
| **Examples** | What good looks like | A few tickets with their correct answers |
| **Delimited input** | Where the data starts and stops | `<ticket>...</ticket>` |
| **Output format** | What shape the answer takes | "Respond with only a JSON object with the keys ..." |
| **Role** | Background and standards | "You are an experienced support lead." |

A good default order: role and task, then definitions, rules and examples, then the input, then the output instructions last, closest to where the model starts writing (lesson 6.1).

### Be explicit

The most effective habit is to write down what you would tell a new colleague doing the task for the first time:

- **Define every label.** "Billing" and "refund" overlap. Say where the line is.
- **Cover the edge cases you know about.** Write the rule, not just "be careful".
- **Say what to do when information is missing.** Otherwise the model will often supply something plausible.
- **Name the output fields exactly**, with their allowed values.
- **Say what to do, not only what not to do.** "Respond with only the JSON object" works better than a list of things to avoid.
- **Give the reason** when a rule is not obvious. A model that knows why a rule exists applies it more sensibly to cases you did not foresee.

### Examples

Showing a few input-output pairs ("few-shot prompting") is the most powerful way to convey format and judgement, and the most dangerous:

- **Models imitate examples closely**, including their mistakes, their length and their quirks.
- **Choose examples for coverage**: one per category, and especially the hard cases near the boundaries.
- **Vary them**, or the model will copy surface features: if every example is short, answers will be short.
- **Keep them correct.** A wrong example teaches the wrong rule, confidently.

### Delimiters

Wrap input data in clear markers, such as XML-style tags. It tells the model where the data begins and ends, lets you refer to it by name ("the text in `<ticket>` tags"), and is the first defence against instructions hidden in the data (lesson 6.8).

### Step-by-step reasoning

For tasks that need reasoning, asking the model to work through the problem before answering helps (lesson 5.11). Current models with built-in reasoning do this without being asked; for them, describe the goal and constraints and let the model think. For a classification like this lesson's, reasoning adds cost and little else.

### Role prompts

"You are an expert X" sets tone and vocabulary and sometimes standards. It does not add knowledge the model lacks. A specific role with a specific audience ("explain to a new support agent in their first week") does more than a grand title.

## Build it from scratch

[prompt_patterns.py](prompt_patterns.py) represents a prompt as named parts and assembles them in a fixed order:

```python
@dataclass(frozen=True)
class Prompt:
    task: str
    role: str = ""
    definitions: dict[str, str] = field(default_factory=dict)
    examples: tuple[tuple[str, dict], ...] = ()
    output: str = ""
    rules: tuple[str, ...] = ()
    delimit_input: bool = False
```

Building prompts from parts makes them testable and makes every change a small, reviewable difference (exercise 3).

### The ablation

An **ablation** starts from the simplest version and adds one part at a time, measuring each version on the same 300 tickets, 81 of them ambiguous.

```bash
uv run python tracks/06-prompt-and-context-engineering/lessons/02-core-prompt-patterns/prompt_patterns.py
```

The model is `SimLLM`, the course simulator, so **these numbers come from its documented rules, not from a real model** (see lesson 6.1 and `src/aicourse/simllm.py`). They show what each pattern is for and how to measure it. Run with `AICOURSE_LLM=claude` for a real model's numbers.

```
prompt                            valid  correct  ambiguous  urgency  invented
task only                            0%       0%         0%       0%        0%
+ output format                    100%      83%        51%      77%       33%
+ definitions                      100%      96%        93%      77%       33%
+ urgency and null rules           100%      97%        95%      96%        0%
+ examples of the hard cases       100%      98%        99%      95%        0%
+ role and delimited input         100%      97%       100%      94%        0%
```

- **valid**: the reply is exactly a JSON object with the three keys, usable by a program as it stands.
- **correct**: valid, with the right category.
- **ambiguous**: correct on the 81 tickets that mention cues from two categories.
- **invented**: of tickets with no order number, how often one was made up.

Read each step against the gap it closes:

- **Task only: 0% valid.** The model answers in a sentence. A human could read it; a program cannot.
- **Output format** fixes the shape. Accuracy on ambiguous tickets is 51%, a coin toss between the two plausible categories.
- **Definitions** take ambiguous tickets from 51% to 93%. Nothing else in the table moves accuracy as much. The model was not failing to understand; it was never told the rule.
- **Explicit rules** fix urgency (77% to 96%) and stop invented order IDs (33% to 0%). One sentence, "set it to null; never invent one", removes a whole class of error.
- **Examples** add little on top, and the solutions show the remaining gain is within the noise (McNemar p = 0.63).
- **Role and delimiters** change nothing measurable here. Delimiters earn their place in lesson 6.8, against injected instructions.

### Examples cut both ways

The best prompt with no examples, with correct examples of the hard cases, and with the same examples but the refund cases mislabelled as billing:

```
  no examples                          100%      97%        95%      96%        0%
  correct examples                     100%      98%        99%      95%        0%
  refund examples labelled billing     100%      86%        70%      95%        0%
```

Wrong examples beat the definitions: ambiguous accuracy falls from 95% to 70%. Examples are not decoration. Check every one as carefully as code.

The solutions also try examples chosen at random instead of for coverage: three random draws scored 97.0%, 92.7% and 95.0%. Which examples you happen to pick matters, so choose them deliberately and measure the choice.

### A linter

`lint` flags faults that are easy to detect: JSON requested without key names, no stated output, vague words ("appropriately", "as needed"), unfilled `{placeholders}`, and shouting in capitals.

```
  - asks for JSON but does not name the keys
  - vague wording: 'appropriately'
  - unfilled template placeholder
  - emphasis in capitals (APPROPRIATELY, JSON, ALWAYS...): state it once, clearly
```

Capitals and "ALWAYS" are a habit from older, less attentive models. Current models follow instructions closely, and heavy emphasis makes them over-apply the emphasized rule. State a rule once, clearly, with its reason.

A linter catches typos of prompting. Only an evaluation (lesson 6.6) tells you whether a prompt works.

## In production

- **Keep prompts in version control**, as files or as code like the `Prompt` class, reviewed like code. A prompt change is a behaviour change.
- **Separate the stable instructions from the per-request input.** Stable parts go in the system prompt, which can be cached (lesson 6.5).
- **Ask the model to help write the prompt.** Describe the task and edge cases and have a strong model draft the instructions and examples; then measure the draft.
- **Prefer structured outputs to format instructions** where the API supports them (lesson 6.3). A format instruction asks; a schema enforces.
- **Re-test prompts when you change models.** Prompts tuned to one model's habits can do worse on its successor, especially heavy-handed ones.
- **Keep an examples file** of hard cases from production, and draw prompt examples and test cases from it.

## Pitfalls

- **Undefined labels** that overlap.
- **No instruction for missing information**, and then surprise at invented values.
- **Judging a prompt on three examples.**
- **Unchecked examples**, which teach their mistakes.
- **All examples alike**, which narrows the output.
- **Instructions in capitals and absolutes**, which over-trigger.
- **Changing several parts at once** and crediting the wrong one.
- **Putting user input inside the system prompt.**

## Exercises

See [exercises.md](exercises.md). Solutions: [prompt_patterns_solutions.py](prompt_patterns_solutions.py).

## Quiz

1. Which part of the prompt made the biggest difference on ambiguous tickets, and why?
2. What single rule stopped the model from inventing order IDs?
3. Why can examples make a prompt worse?
4. What makes a good set of examples?
5. Why put the output instructions at the end?
6. What does a role prompt add, and what does it not?

<details>
<summary>Answers</summary>

1. Definitions. The ambiguous tickets need a rule that decides between two categories, and only the definitions state it.
2. Telling it to use null when there is no order number and never to invent one.
3. Models imitate examples closely, including wrong labels and incidental features.
4. Correct, varied, covering every category and especially the boundary cases.
5. They are followed most reliably close to where the model starts writing, especially after long input.
6. Tone, vocabulary and standards; not knowledge the model lacks.

</details>

## Interview questions

1. **How do you improve a prompt systematically?** Build an evaluation set, change one part at a time, measure each version on the same cases, keep changes that help beyond the noise, and review failures.
2. **A classifier confuses two categories. What do you change?** Define both categories precisely with the rule that separates them, add examples of the boundary cases, then measure.
3. **The model invents values for missing fields. How do you stop it?** State explicitly what to output when the information is absent, allow null in the schema, and test on inputs that lack the field.
4. **When are few-shot examples worth it?** When format or judgement is hard to describe; choose them for coverage, verify them, and measure against no examples.
5. **Why do heavily emphasized instructions backfire on current models?** Models follow instructions closely, so emphasis leads them to over-apply the rule; state it once with a reason.
6. **How do you manage prompts in a codebase?** Version-controlled, built from parts, tested by an evaluation in CI, with diffs reviewed like code.
