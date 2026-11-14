# Exercises: 5.6 Decoding and sampling

Solutions are in [decoding_solutions.py](decoding_solutions.py).

## 0. By hand

A model's next-token probabilities are: `the` 0.5, `a` 0.3, `one` 0.15, `zebra` 0.05.

1. Which tokens survive top-k with `k = 2`? What are their probabilities after renormalizing?
2. Which survive top-p with `p = 0.8`? With `p = 0.81`?
3. The logits are `ln` of those probabilities. At temperature 0.5, what is the probability of `the`? (Dividing a log by 0.5 squares the probability, before renormalizing.)
4. In the toy model of the lesson, what is the probability of the sequence greedy produces, and of the best sequence?

<details>
<summary>Answers</summary>

1. `the` and `a`: 0.625 and 0.375.
2. With 0.8: `the` and `a`, which reach exactly 0.8. With 0.81: `one` is needed as well.
3. Squares: 0.25, 0.09, 0.0225, 0.0025, total 0.365. `the` gets `0.25 / 0.365 = 0.68`.
4. 0.25 and 0.36.

</details>

## 1. Entropy

Write `entropy(logits)`, the entropy of the next-token distribution in nats. Compute it for the story model after `"once there was a"`, after `"once there was a fox"` and after `"mia the cat lived in a town. one day"`. Explain each value.

<details>
<summary>Answer</summary>

2.08, 0.01 and 0.03. The first is `ln(8)`: eight animals, equally likely. The second and third are nearly zero: ` named` must follow, and the pronoun is fixed by the name. Entropy tells you, step by step, where the model is choosing and where it is certain.

</details>

## 2. Min-p

Write `min_p_filter(logits, min_p)`: keep tokens whose probability is at least `min_p` times the top token's. How does it behave when the model is confident, and when the distribution is flat? Compare with top-p in each case.

<details>
<summary>Answer</summary>

When one token dominates, the threshold is high and nearly everything else is removed. When the distribution is flat, the threshold is low and everything is kept. Like top-p it adapts to confidence, and it is defined relative to the best option, which some find easier to reason about.

</details>

## 3. Nucleus size

Write `nucleus_size(logits, p)`, the number of tokens top-p keeps. Compute it at each step of a generated story with `p = 0.9` and print it next to each token. Where is it 1, and where is it large?

## 4. Force a choice

Write `option_constraint(tokenizer, prompt_length, options, stop)`: a function for `generate`'s `allowed` argument that permits only tokens which continue toward one of the options, and the stop token once an option is complete. Use it to force the object in `"tom the dog lived in a farm. one day he found a red"` to be ` kite` or ` key`, then ` banana` or ` shell`.

Options may tokenize to several tokens and may share a prefix. Does your function handle both?

## 5. Find the best settings

For temperatures 0.6, 0.8, 1.0, 1.2 and top-p values 0.8, 0.9, 1.0, measure `valid` and `distinct` over 50 stories. Which combinations give 100% validity with full diversity? Is there a single best setting, or a region?

## 6. Repetition penalty

Generate 20 stories at temperature 0.8 with repetition penalties of 1.0, 1.3 and 2.0 and measure validity. Explain what goes wrong.

<details>
<summary>Answer</summary>

Validity falls as the penalty rises: measured, 100% at 1.0, 70% at 1.3 and 5% at 2.0. A correct story *must* repeat the character's name, the pronoun and the object. The penalty makes exactly those tokens less likely, so the model switches to a different name or object. Repetition penalties suit free prose, and damage text whose correctness depends on repeating.

</details>

## 7. Stretch: a JSON constraint

Write an `allowed` function that forces the output to match `{"name": "<one of 8 names>", "animal": "<one of 8 animals>"}` exactly, character by character through the tokenizer. Generate from a prompt that tells the story so far. How often does the constrained output agree with the story?
