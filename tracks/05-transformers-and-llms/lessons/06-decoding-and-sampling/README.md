# 5.6 Decoding and sampling

**Time:** about 3 hours. **Prerequisites:** 5.3. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Explain what temperature, top-k and top-p do to a probability distribution
- Choose sampling settings for a task and say why
- Explain why greedy decoding and beam search are rarely used for open-ended generation
- Force a model's output to follow a format with constrained decoding

## Why it matters

A model does not produce text. It produces, at every step, a probability for each token in its vocabulary. Something else picks one. That choice is the **decoding strategy**, and it is the part of generation you control directly: `temperature`, `top_p` and `top_k` are parameters of nearly every model API.

The same model with different settings can be repetitive, sensible or incoherent. And the technique behind "structured outputs", where an API guarantees valid JSON, is a decoding technique, not a training one. This lesson builds all of it on the model from lesson 5.3.

## Concept

### The starting point

At each step the model outputs logits, one per token. A softmax turns them into probabilities. Suppose that after some prompt the top of the distribution is:

| Token | Logit | Probability |
|---|---|---|
| ` cat` | 2.0 | 0.64 |
| ` dog` | 1.0 | 0.24 |
| ` fox` | 0.0 | 0.09 |
| ` xyl` | -1.0 | 0.03 |

### Greedy decoding

Always take the most likely token. It is deterministic and safe at each step. It has two problems. The output is always the same. And the most likely token at each step does not give the most likely *sequence*, as the worked example below shows.

### Sampling and temperature

**Sampling** draws a token at random according to the probabilities: ` cat` 64% of the time, ` dog` 24%, and so on.

**Temperature** reshapes the distribution first by dividing the logits by `T`:

| Token | T = 0.5 | T = 1 | T = 2 |
|---|---|---|---|
| ` cat` | 0.87 | 0.64 | 0.47 |
| ` dog` | 0.12 | 0.24 | 0.29 |
| ` fox` | 0.02 | 0.09 | 0.17 |
| ` xyl` | 0.00 | 0.03 | 0.11 |

Below 1, the distribution sharpens toward the top token; as `T` approaches 0 it becomes greedy. Above 1 it flattens, and unlikely tokens are chosen more often. Temperature never changes the *order* of the tokens, only how much the order matters.

### The tail problem, and top-k and top-p

A vocabulary has tens of thousands of tokens. Even if each unlikely token has a tiny probability, together they can add up to several percent. Sample enough tokens and you will eventually draw from this tail, and one bad token can derail everything after it, because the model then continues from its own mistake.

Two filters cut the tail before sampling:

- **Top-k** keeps the `k` most likely tokens. Simple, but `k` is the same whether the model is sure or unsure.
- **Top-p**, or **nucleus sampling**, keeps the smallest set of top tokens whose probabilities add up to at least `p`. With `p = 0.8` in the table above, ` cat` and ` dog` (0.88 together) are kept. The set adapts: when the model is confident it may hold one token; when the model is unsure it holds many.

After filtering, the remaining probabilities are renormalized and a token is sampled.

### Why greedy is not optimal: a worked example

A toy model. After the start, `A` has probability 0.5 and `B` 0.4. After `A`, the next token is a coin toss between `C` and `D`. After `B`, `C` follows with probability 0.9.

- Greedy takes `A` (0.5), then `C` (0.5): the sequence has probability `0.5 × 0.5 = 0.25`.
- The sequence `B C` has probability `0.4 × 0.9 = 0.36`. Greedy never finds it.

**Beam search** keeps the `width` most probable partial sequences at every step instead of one. With a width of 2 it keeps both `A` and `B`, extends each, and finds `B C`.

### Why beam search is not used for open-ended text

Beam search suits tasks with one right answer, such as translation and speech recognition. For open-ended generation it has well-known problems. The most probable text is often bland and repetitive, because people do not write the most probable sentence. Its beams tend to be near-copies of one another. And it is not guaranteed to beat greedy: it finds the best sequence only among those it kept. The experiment below shows that happening.

### Repetition penalties

Models can fall into loops, especially at low temperature. A **repetition penalty** lowers the logits of tokens that already appear in the text. Frequency and presence penalties in model APIs are variants. Use them lightly: some repetition is correct, such as a character's name or a variable in code.

### Constrained decoding

Before sampling, set the logits of every token that is not allowed to minus infinity. The model can then only produce permitted tokens.

What is "allowed" can depend on what has been written so far. If the output must be one of three labels, allow only tokens that continue toward one of them. If it must be valid JSON matching a schema, a small state machine tracks where in the structure the output is and allows only tokens that keep it valid. This is how APIs guarantee well-formed structured output. The model still chooses among the valid options according to its own probabilities; it simply cannot leave the format.

### Choosing settings

| Task | Typical settings | Why |
|---|---|---|
| Extraction, classification, code edits | Temperature 0 or near it | One right answer; you want consistency |
| General chat and writing | Temperature 0.7 to 1.0, top-p 0.9 to 1.0 | Natural variety without the tail |
| Brainstorming, many alternatives | Temperature 1.0 or above, with top-p | Diversity is the goal |
| Structured output | Constrained decoding | Format is guaranteed instead of hoped for |

Change temperature or top-p, not both at once, until you know what each does for your task. Note also that temperature 0 does not make a hosted model perfectly deterministic: ties, hardware and batching can change results slightly between calls.

## Build it from scratch

[decoding.py](decoding.py) implements each piece as a small function on a vector of logits.

```python
def top_p_filter(logits, p):
    ordered, order = logits.sort(descending=True)
    probabilities = torch.softmax(ordered, dim=-1)
    keep = (probabilities.cumsum(dim=-1) - probabilities) < p    # mass *before* this token is below p
    out = torch.full_like(logits, float("-inf"))
    out[order[keep]] = logits[order[keep]]
    return out
```

The subtraction matters: a token is kept if the probability accumulated *before* it is still below `p`, so the token that crosses the threshold is included and the top token is always kept.

The generation loop applies the steps in the conventional order: constraints and penalties, then temperature, then top-k and top-p, then sample.

### The experiment

The model from lesson 5.3 generates 50 stories under each setting. A story is **valid** if it keeps one name, the matching pronoun and one object, and finishes. **Distinct** is the fraction of the 50 that differ from one another.

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/06-decoding-and-sampling/decoding.py
```

```
settings                        valid  distinct  log-prob per token
greedy (temperature 0)           100%        2%              -0.322
temperature 0.5                  100%      100%              -0.390
temperature 0.8                  100%      100%              -0.402
temperature 1.0                   94%      100%              -0.420
temperature 1.5                   54%      100%              -0.979
temperature 2.0                    6%      100%              -4.132
temperature 1.5, top-k 5          80%      100%              -0.485
temperature 1.5, top-p 0.9        92%      100%              -0.431
temperature 2.0, top-p 0.9        20%      100%              -2.374
```

- **Greedy** gives a valid story and gives the same one all 50 times: 2% distinct.
- **Temperatures from 0.5 to 0.8** are valid every time and never repeat.
- **At 1.0**, sampling from the model's unmodified distribution, 6% of stories break a rule. That is the tail: small probabilities on wrong tokens, drawn occasionally over 50 tokens.
- **At 1.5 and 2.0** quality collapses. A sample at 2.0 begins: `once there was a cat made mia feel�the lived happy.tom the`. The `�` is a broken byte sequence from lesson 5.1.
- **Top-p repairs much of it.** At temperature 1.5, top-p 0.9 raises validity from 54% to 92% with no loss of diversity, and does better than top-k 5.

### Beam search on the same model

```
toy model, probability of the whole sequence:
  greedy: tokens [0, 1, 3, 5], probability 0.25
  beam 2: tokens [0, 2, 3, 5], probability 0.36

method        log-probability  story
greedy                 -15.47  once there was a bird named tom who lived in a meadow. one day he found a green ball. ...
beam 4                 -15.73  once there was a bird named tom who lived in a meadow. while walking he found a tiny sto...
sample                 -23.72  once there was a bear named ben who lived in a meadow. while walking he found a yellow s...
```

On the toy model beam search wins, as in the worked example. On the story model, beam search with a width of 4 found a *less* probable story than greedy, and widening it to 32 did not help. The corpus has many equally likely choices: eight animals, eight names, seven colours. Dozens of partial stories are almost tied, the beam fills up with near-identical variants of one of them, and the path that greedy follows is pushed out. Beam search is a heuristic too.

Notice also that the sampled story has a much lower probability than either and is a perfectly good story. Probability under the model and quality are different things.

### Constrained decoding

```
constrained choice after 'mia the cat lived in a town. one day':
  ' she': 0.996
  ' he': 0.004
  ' they': 0.000
```

`choose` scores each permitted continuation and renormalizes over them. The model is used as a classifier, and it cannot answer outside the options. In the solutions, `option_constraint` does the same inside the generation loop, one token at a time: after `... he found a red`, the model's free choice is ` bell`; restricted to ` kite` or ` key` it writes ` key`; restricted to ` banana` or ` shell` it writes ` shell`, never having seen a banana.

## In production

- **API parameters.** `temperature`, `top_p`, sometimes `top_k`, plus frequency and presence penalties with some providers. Some newer models fix or restrict sampling parameters, especially when extended reasoning is on; check the documentation for the model you use.
- **Structured outputs.** Prefer the provider's structured-output or tool-calling feature over asking for JSON in the prompt and hoping. For open models, libraries such as Outlines and llama.cpp's grammars do constrained decoding from a JSON schema or a grammar.
- **Log-probabilities.** Some APIs return token log-probabilities. They give a confidence signal for classification and are what `choose` computes.
- **Reproducibility.** Record the sampling settings and seed with every evaluation run. Results at different temperatures are not comparable.
- **Sampling several answers** and voting or choosing among them trades cost for reliability. Lesson 5.11 returns to this.
- **Stop sequences and `max_tokens`** are decoding controls too. A reply cut off by the token limit is reported in the stop reason; check it.

## Pitfalls

- **Raising temperature to get "creativity"** and getting incoherence. Add top-p, or keep it at or below 1.
- **Temperature 0 for creative tasks**, then wondering why every output is the same.
- **Assuming temperature 0 is deterministic** across calls to a hosted model.
- **Constraining the format and forgetting the content.** Constrained decoding guarantees valid JSON, not correct values. A model forced to pick between two wrong options picks one.
- **Heavy repetition penalties** on code or structured text, where repeating tokens is required.
- **Comparing models at different sampling settings.**
- **Constraints that fight the model.** If the allowed tokens are all very unlikely, the output is valid and poor. Tell the model the format in the prompt as well.

## Exercises

See [exercises.md](exercises.md). Solutions: [decoding_solutions.py](decoding_solutions.py).

## Quiz

1. What does a temperature below 1 do? Does it change which token is most likely?
2. How does top-p differ from top-k?
3. Why does sampling at temperature 1 with no filter sometimes produce bad tokens?
4. Give an example where greedy decoding does not find the most probable sequence.
5. Why is beam search rarely used for chat?
6. How does constrained decoding guarantee valid output, and what does it not guarantee?

<details>
<summary>Answers</summary>

1. It sharpens the distribution toward the likeliest tokens. The order of tokens is unchanged.
2. Top-k keeps a fixed number of tokens. Top-p keeps as many as are needed to reach a total probability, so the number adapts to how confident the model is.
3. Thousands of unlikely tokens together hold a noticeable share of the probability, and over many steps one of them is eventually drawn.
4. First token A at 0.5 followed by a coin toss gives 0.25; first token B at 0.4 followed by a 0.9 choice gives 0.36. Greedy takes A.
5. The most probable text is bland and repetitive, beams lack diversity, it costs several times more, and it is not guaranteed to beat greedy.
6. Tokens that would break the format are given zero probability before sampling. It guarantees the form, not that the content is right.

</details>

## Interview questions

1. **Explain temperature, top-k and top-p.** Temperature rescales logits before the softmax; top-k and top-p truncate the distribution to the likeliest tokens by count or by cumulative probability; then renormalize and sample.
2. **What settings would you use for a data-extraction pipeline, and for a story generator?** Near-zero temperature with structured output for extraction; moderate temperature with top-p for stories.
3. **How do structured-output features work?** Constrained decoding: a grammar or schema is compiled into a state machine that masks invalid tokens at every step.
4. **Your model's output loops, repeating a phrase. What do you try?** Raise the temperature slightly or add top-p, add a mild repetition or frequency penalty, check for a prompt that invites repetition, and check the stop conditions.
5. **Why is the highest-probability output not the best output?** Human text is not maximally probable; maximizing likelihood yields generic, repetitive text. Quality and likelihood are correlated only up to a point.
6. **You run the same prompt twice at temperature 0 and get different answers. Why?** Floating-point non-determinism across hardware and batching, ties between tokens, or server-side changes; determinism is not guaranteed.
