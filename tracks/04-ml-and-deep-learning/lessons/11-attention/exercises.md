# Exercises: 4.11 Attention

Solutions are in [attention_solutions.py](attention_solutions.py).

## 0. By hand

Keys `k₁ = [1, 0]`, `k₂ = [0, 1]`; values `v₁ = [2, 0]`, `v₂ = [0, 6]`; `d = 2`.

1. For the query `q = [0, 0]`, compute the weights and the output.
2. For `q = [0, 2.83]` (so that `q·k₂ / √2 = 2`), compute the weights and the output. (`e² ≈ 7.39`.)
3. A sequence has 4 tokens and a causal mask. Position 2 (counting from 0) has raw scores `[1, 1, 1, 5]`. What are its attention weights?

<details>
<summary>Answers</summary>

1. Both scores are 0, so the weights are `0.5, 0.5` and the output is `[1, 3]`: with no preference, attention averages everything.
2. Scores `0` and `2`: weights `1 / 8.39 ≈ 0.119` and `7.39 / 8.39 ≈ 0.881`. Output `≈ [0.24, 5.29]`.
3. Position 2 may see positions 0, 1 and 2 only. The score of 5 at position 3 is masked out, leaving three equal scores: `[1/3, 1/3, 1/3, 0]`.

</details>

## 1. Padding masks

Write `padding_mask(lengths, max_length)` returning a `(batch, max_length)` array that is true where a real token is. Then write `combined_mask(length, real_length)` returning a `(length, length)` mask that is both causal and hides padding. Run self-attention with it and confirm that no position attends to padding.

## 2. Sinusoidal positions

The original transformer added fixed position vectors made of sines and cosines:

```
PE[pos, 2i]     = sin(pos / 10000^(2i / d))
PE[pos, 2i + 1] = cos(pos / 10000^(2i / d))
```

Write `sinusoidal_positions(length, d_model)`. Check that every position gets a distinct vector and that nearby positions have more similar vectors than distant ones. What is one advantage of a fixed formula over a learned embedding table?

<details>
<summary>Answer</summary>

It is defined for any position, including ones longer than any sequence seen in training, whereas a learned table has no entry beyond its size. It also adds no parameters. In practice neither extrapolates well to much longer sequences, which is one reason relative schemes took over.

</details>

## 3. Cross-attention

Write `cross_attention(decoder_states, encoder_states)`: queries from one sequence, keys and values from another. If the decoder has 3 positions and the encoder 7, what are the shapes of the output and the weights? In a translation model, what would a row of these weights show?

<details>
<summary>Answer</summary>

Output `(3, d)`, weights `(3, 7)`. Each row shows which source-language words the model drew on while producing one target-language word: a soft alignment between the two sentences.

</details>

## 4. The cost

Write `attention_cost(length, d_model)` returning the number of score entries and of multiplications for one self-attention layer. Fill in the number of score entries:

| Context length | Score entries per head |
|---|---|
| 1,000 | |
| 10,000 | |
| 100,000 | |
| 1,000,000 | |

A model has 40 layers and 32 heads. How many scores are computed in total for a 100,000-token context? What does this imply about very long prompts?

<details>
<summary>Answer</summary>

One million, one hundred million, ten billion, one trillion. For 100,000 tokens: `10¹⁰ × 40 × 32 = 1.28 × 10¹³` scores. Cost grows with the square of the context, so a prompt ten times longer is on the order of a hundred times more attention work. Filling the context window "because it fits" is expensive, which is the argument for retrieval and for keeping context short.

</details>

## 5. Sharp or diffuse

Write `attention_entropy(weights)` returning the entropy in bits of each row of weights (lesson 3.7). Train the lesson's memory-task model and compute the entropy of each head's weights at the last position. Which head is sharply focused, and on what? What is the largest possible entropy for a sequence of 80 tokens?

## 6. Break it

Using the lesson's code, show each failure and explain it:

1. Remove the division by `√d` and compute attention weights for random vectors of dimension 1,024. What do the weights look like?
2. Apply the causal mask *after* the softmax, by multiplying the weights by it. What property is lost?
3. Mask every position in a row. What comes out?

<details>
<summary>Answers</summary>

1. Scores have a standard deviation around 32, so the softmax is almost one-hot: nearly all weight on a single key, as at a very low temperature, and almost no gradient to the others.
2. The rows no longer sum to 1. Earlier positions, which lose most of their weights, receive outputs that are scaled down.
3. `NaN`. The softmax of a row of negative infinities divides zero by zero.

</details>

## 7. Stretch: a harder memory task

Change the task so the label is the token at a position given by the *last* token: if the last token is 2, the answer is the token at position 2. Train the attention classifier on it. Does one layer suffice? Inspect the attention weights and describe what the model learned to do.
