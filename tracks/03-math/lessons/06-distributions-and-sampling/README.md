# 3.6 Distributions and sampling

**Time:** about 3 hours. **Prerequisites:** 3.5, 1.8.

**After this lesson you can:**

- Turn a model's raw scores into probabilities with softmax
- Explain exactly what temperature, top-k and top-p do to a distribution
- Implement the sampling step of a language model
- Describe the normal distribution and why averages follow it

## Why it matters

A language model does not output text. It outputs a score for every token in its vocabulary, and a separate, simple procedure picks one. That procedure is where "creative" versus "deterministic" behaviour comes from, and where the settings called temperature, top-k and top-p live. People adjust them by superstition. After this lesson you will know what each does to the numbers.

The second half covers the normal distribution and the central limit theorem, which is the reason an average over a test set has a predictable error, and the foundation of lesson 3.9.

## Concept

### From logits to probabilities: softmax

The model's final layer produces one real number per token, called a **logit**. Logits can be any size and sign. **Softmax** turns them into a probability distribution:

```
pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)
```

Exponentiating makes everything positive and stretches differences; dividing by the total makes the results sum to 1. Two properties to remember:

- **Order is preserved.** The largest logit gets the largest probability.
- **Only differences matter.** Adding the same constant to every logit changes nothing.

A running example, a model choosing the next word from five candidates:

| Token | the | a | cat | dog | zebra |
|---|---|---|---|---|---|
| Logit | 3.0 | 2.5 | 1.0 | 0.5 | −2.0 |
| Probability | 0.546 | 0.331 | 0.074 | 0.045 | 0.004 |

### Temperature

Divide the logits by a number `T` before the softmax:

```
pᵢ = softmax(zᵢ / T)
```

| Temperature | the | a | cat | dog | zebra |
|---|---|---|---|---|---|
| 0.2 | 0.924 | 0.076 | 0.000 | 0.000 | 0.000 |
| 0.7 | 0.635 | 0.311 | 0.036 | 0.018 | 0.001 |
| 1.0 | 0.546 | 0.331 | 0.074 | 0.045 | 0.004 |
| 2.0 | 0.398 | 0.310 | 0.146 | 0.114 | 0.033 |

- **Below 1** sharpens the distribution: dividing by a small number enlarges the gaps between logits, so the top choice takes almost everything. As `T` approaches 0 it becomes **greedy** decoding: always the most likely token.
- **Above 1** flattens it: gaps shrink, unlikely tokens gain probability, and output becomes more varied and eventually incoherent.
- **Exactly 1** uses the model's distribution as it is.

Temperature never changes the *ranking* of tokens. It changes how much of the probability the top-ranked ones hold.

### Truncation: top-k and top-p

A vocabulary has a long tail of tokens that are each very unlikely but together hold real probability. Sampling from the full distribution occasionally picks one, and a single bad token can derail everything after it. Truncation removes the tail before sampling.

**Top-k** keeps the `k` most likely tokens and renormalizes. With `k = 2` above: `the` 0.622, `a` 0.378, everything else zero.

**Top-p**, or **nucleus sampling**, keeps the smallest set of top tokens whose probabilities add up to at least `p`. With `p = 0.9`: `the` (0.546) is not enough, adding `a` reaches 0.877, still short, adding `cat` reaches 0.951. So three tokens are kept, renormalized to 0.574, 0.348, 0.078.

The difference is that top-p adapts. When the model is confident, say 97% on one token, top-p of 0.9 keeps one token. When it is unsure across many, it keeps many. A fixed `k` keeps too many in the first case and too few in the second. That is why top-p is the more common default.

### Drawing a sample

To pick an index according to a distribution, lay the probabilities end to end along the interval from 0 to 1, draw a uniform random number, and see which segment it lands in:

```
|------ the ------|--- a ---|cat|dog|z|
0               0.546     0.877 ...   1
```

A larger probability is a longer segment, so it is hit more often. This is **inverse-CDF sampling**: a cumulative sum and a binary search.

Because sampling uses random numbers, the same prompt can produce different text each time. Fixing the random seed makes it reproducible, in code you control.

### The whole decoding step

```
logits -> divide by temperature -> softmax -> top-k and/or top-p -> sample
```

Then append the chosen token and run the model again. That loop is text generation.

### The normal distribution

The **normal** or Gaussian distribution is the bell curve, defined by a mean and a standard deviation. About 68% of values fall within one standard deviation of the mean, 95% within two, and 99.7% within three.

It appears everywhere for a specific reason, the **central limit theorem**: the average of many independent values is approximately normally distributed, whatever the distribution of the individual values, and its standard deviation is the original standard deviation divided by `√n`.

That last fact drives all of evaluation. If you average scores over 100 test examples, the average's uncertainty is one-tenth of a single score's spread. To halve the uncertainty you need four times the examples. Lesson 3.9 builds on this.

Weights of neural networks are initialized from normal distributions, and diffusion models generate images by starting from normally distributed noise.

## Build it from scratch

[sampling.py](sampling.py), tested in [test_sampling.py](test_sampling.py). Run it to reproduce the tables above:

```bash
uv run python tracks/03-math/lessons/06-distributions-and-sampling/sampling.py
```

Softmax with temperature, subtracting the maximum for numerical stability (lesson 1.8):

```python
scaled = np.asarray(logits, dtype=float) / temperature
e = np.exp(scaled - scaled.max())
return e / e.sum()
```

Nucleus filtering sorts, accumulates, and finds where the running total crosses `p`:

```python
order = np.argsort(-probabilities)
cumulative = np.cumsum(probabilities[order])
keep_count = int(np.searchsorted(cumulative, p - 1e-12) + 1)
```

The sampler is one line, using the cumulative sum and a binary search:

```python
return int(np.searchsorted(np.cumsum(probabilities), rng.random(), side="right"))
```

And the full step:

```python
def sample_next_token(logits, rng, temperature=1.0, top_k=None, top_p=None):
    if temperature == 0:
        return greedy(logits)
    probabilities = softmax(logits, temperature)
    if top_k is not None:
        probabilities = top_k_filter(probabilities, top_k)
    if top_p is not None:
        probabilities = top_p_filter(probabilities, top_p)
    return sample_categorical(probabilities, rng)
```

The tests check behaviour statistically: 20,000 draws from `[0.5, 0.3, 0.2]` land within 1.5 points of those frequencies, and sampling with `top_k=2` never produces a third token.

One bug surfaced while writing this lesson and is worth knowing about. The first `top_k_filter` kept every token whose probability was at least the k-th largest value. When several tokens tie at that value, it keeps more than `k`. The fix selects exactly `k` indices. Ties are common in practice, in quantized models and in small test cases, and a test with tied probabilities is what caught it.

The last test demonstrates the central limit theorem: means of 100 draws from a heavily skewed exponential distribution come out bell-shaped, with standard deviation `1 / √100`.

## In production

- **API parameters differ by provider and model.** Many expose `temperature` and `top_p`; some of the newest reasoning models fix sampling settings and reject these parameters entirely. Read the documentation for the model you are calling rather than assuming.
- **Temperature 0 is not a guarantee of identical output.** Hardware differences, batching and floating-point effects cause small variations, and providers update models. For repeatable results, cache responses.
- **Sensible defaults.** Low temperature for extraction, classification and code. Higher for brainstorming and creative writing. Adjust temperature or top-p, not both at once.
- **When you run the model yourself** (lesson 12), all of these are yours to set, along with others: repetition penalties, min-p, and **constrained decoding**, which masks tokens that would violate a grammar or JSON schema before sampling, guaranteeing valid structure.
- **Beam search** keeps several partial sequences and extends the best; it is common in translation and rare in chat models, where it produces bland text.

## Pitfalls

- **Believing temperature adds knowledge or creativity.** It only redistributes probability among tokens the model already scored.
- **Using high temperature for factual tasks.** It raises the chance of picking a less likely, more often wrong, token.
- **Expecting determinism from temperature 0** across runs, machines or model versions.
- **Evaluating a sampled system with one run.** Different runs give different answers; run several and report the spread (lesson 3.9).
- **Setting top-k and top-p and temperature all at once** without knowing how they interact. Change one thing at a time.
- **Softmax overflow.** `exp` of a large logit overflows; subtract the maximum first.
- **Truncation ties**, as described above.

## Exercises

See [exercises.md](exercises.md). Solutions: [sampling_solutions.py](sampling_solutions.py).

## Quiz

1. What does softmax do to a vector of logits?
2. Does adding 5 to every logit change the probabilities?
3. What happens to the distribution as temperature goes toward 0? Toward infinity?
4. Does temperature change which token is most likely?
5. Why does top-p adapt to the model's confidence while top-k does not?
6. If you quadruple the size of a test set, what happens to the uncertainty of the average score?

<details>
<summary>Answers</summary>

1. Makes them positive and sum to 1 while preserving their order: a probability distribution.
2. No. Only differences between logits matter.
3. Toward 0 it concentrates on the top token (greedy). Toward infinity it becomes uniform.
4. No. It changes how much probability the top tokens hold, not their ranking.
5. Top-p keeps however many tokens are needed to reach a probability mass, which is few when one token dominates and many when probability is spread out. Top-k always keeps the same number.
6. It halves, because it scales with `1 / √n`.

</details>

## Interview questions

1. **What does temperature do, mathematically?** Divides logits before softmax; below 1 sharpens, above 1 flattens; limit 0 is argmax; ranking unchanged.
2. **Top-k versus top-p.** Fixed count versus fixed probability mass; top-p adapts to the shape of the distribution.
3. **Why is an LLM non-deterministic, and how would you make outputs reproducible?** Sampling; lower temperature, fix the seed where you control the sampler, and cache; note that hosted APIs may still vary.
4. **How does constrained or structured decoding work?** Mask the logits of tokens that would violate the grammar or schema, then sample from what remains.
5. **Walk through generating one token.** Forward pass to logits for the last position, temperature, softmax, truncation, sample, append, repeat.
6. **What is the central limit theorem and why does it matter for evaluation?** Averages are approximately normal with standard deviation shrinking as `1 / √n`; it justifies confidence intervals on benchmark scores.
