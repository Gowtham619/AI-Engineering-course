# Exercises: 3.7 Information theory

Solutions are in [information_theory_solutions.py](information_theory_solutions.py).

## 0. By hand

1. The entropy of `[0.5, 0.25, 0.125, 0.125]` in bits.
2. The cross-entropy of that distribution against the uniform prediction `[0.25, 0.25, 0.25, 0.25]`.
3. The KL divergence between them.
4. A model assigns probabilities 0.5, 0.25 and 0.125 to the three tokens that actually occurred. What are its mean bits per token and its perplexity?

<details>
<summary>Answers</summary>

1. `0.5·1 + 0.25·2 + 0.125·3 + 0.125·3 = 1.75` bits.
2. Every outcome has surprise 2 bits under the uniform prediction, so 2 bits.
3. `2 − 1.75 = 0.25` bits.
4. Surprises of 1, 2 and 3 bits average to 2 bits per token; perplexity is `2² = 4`.

</details>

## 1. A symmetric divergence

KL divergence is asymmetric and infinite when the supports differ. The **Jensen–Shannon divergence** fixes both: compare each distribution with their average `m = (p + q) / 2`, and average the two KL values. Write `js_divergence(p, q)`. Show it is symmetric, and that for two distributions with no overlap at all it equals exactly 1 bit instead of infinity.

## 2. Label smoothing

Write `label_smoothing_loss(predicted, target_index, smoothing)`, in nats. The target puts `1 − smoothing` on the correct class and spreads `smoothing` evenly over all classes. Compare the loss for predictions `[0.9, 0.05, 0.05]` and `[0.998, 0.001, 0.001]` with smoothing 0.1. Which scores better, and why is that the intended effect?

<details>
<summary>Answer</summary>

The less extreme prediction scores better. With a softened target, pushing a class to near-certainty is penalized through the other classes' terms, so the model is discouraged from becoming overconfident, which tends to improve calibration and generalization.

</details>

## 3. Read a training log

Write `perplexity_from_loss(mean_loss_nats)`. A training run reports these losses: 10.8, 6.2, 4.1, 3.3, 3.0. Convert each to perplexity. The vocabulary has 50,000 tokens: what does the first number tell you? Between which two steps did the model improve most in absolute perplexity, and between which in relative terms?

<details>
<summary>Answer</summary>

Perplexities are about 49,000, 493, 60, 27 and 20. The first matches uniform guessing over the vocabulary, as an untrained model should. The first step is by far the largest improvement in both absolute and relative terms (a factor of 100); the later steps look small on the loss curve but each still cuts the effective number of choices substantially, 27 to 20 being a 26% reduction.

</details>

## 4. Entropy of text

Write `text_entropy_bits_per_char(text)` from the character frequencies. Compute it for a paragraph of English, for the same paragraph with all characters shuffled, and for a string of random letters. What do the first two results show about what this measure captures and misses?

<details>
<summary>Answer</summary>

Shuffling does not change the character frequencies, so the entropy is identical, although the shuffled text is gibberish. Frequency-based entropy ignores order entirely. A language model's cross-entropy is far lower than this figure precisely because it uses context: knowing the preceding text makes the next character much more predictable.

</details>

## 5. Information gain

A decision tree chooses the split that most reduces label entropy. Write `information_gain(parent, children)` where the arguments are class counts. For 10 spam and 10 ham messages, compute the gain of a split into `[10, 0]` and `[0, 10]`, into `[5, 5]` and `[5, 5]`, and into `[8, 2]` and `[2, 8]`.

## 6. Stretch: a bigram model's perplexity

Build a character-level bigram model from a text: for each character, the distribution of the next one, with add-one smoothing (lesson 3.5). Compute its perplexity on a held-out passage. Compare with a model that ignores context and uses only overall character frequencies. How much does one character of context reduce the effective number of choices?
