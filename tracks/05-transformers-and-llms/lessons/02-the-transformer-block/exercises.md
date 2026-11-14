# Exercises: 5.2 The transformer block

Solutions are in [transformer_block_solutions.py](transformer_block_solutions.py).

## 0. By hand

1. A block has `d_model = 64`. Compute the parameters of its attention, its MLP and its two layer norms.
2. An input of shape `(8, 100, 512)` enters a block with 8 heads. Give the shape of: the queries after splitting into heads, the attention weights, the MLP's hidden activation, and the block's output.
3. In a pre-norm model with 24 blocks, how many layer norms are there in total?

<details>
<summary>Answers</summary>

1. Attention: `4 × (64² + 64) = 16,640`. MLP: `(64 × 256 + 256) + (256 × 64 + 64) = 33,088`. Norms: `4 × 64 = 256`. Total 49,984.
2. Queries: `(8, 8, 100, 64)`. Weights: `(8, 8, 100, 100)`. MLP hidden: `(8, 100, 2048)`. Output: `(8, 100, 512)`.
3. Two per block plus the final one: 49.

</details>

## 1. Count a whole model

Write `model_parameters(vocab_size, context, d_model, n_layer, tied)` returning the count for each part and the total. Check it reproduces GPT-2 small's 124,439,808. Then fill in the table, with a vocabulary of 50,257, a context of 1,024 and tied weights:

| Model | Layers | Width | Parameters |
|---|---|---|---|
| GPT-2 small | 12 | 768 | |
| GPT-2 medium | 24 | 1,024 | |
| GPT-2 large | 36 | 1,280 | |

What fraction of GPT-2 small is its embedding table? What happens to that fraction as models grow?

<details>
<summary>Answer</summary>

About 124M, 355M and 774M. The embedding table is 31% of GPT-2 small and about 8% of GPT-2 large: block parameters grow with the square of the width, the embedding only linearly, so in large models nearly everything is in the blocks.

</details>

## 2. A gated feed-forward layer

Many current models replace the MLP with **SwiGLU**: `down( silu(gate(x)) * up(x) )`, three bias-free linear layers, where one branch gates the other. Write `SwiGLU(d_model)` with a hidden width of two thirds of `4 × d_model`. Confirm it has about the same number of parameters as the plain MLP. Why two thirds?

<details>
<summary>Answer</summary>

It has three weight matrices where the MLP has two. Scaling the hidden width by two thirds makes `3 × d × (8d/3) = 8d²`, matching the MLP's `2 × d × 4d = 8d²`, so comparisons between the two are fair.

</details>

## 3. A modern block

Write `ModernBlock(d_model, n_head)`: pre-norm with `nn.RMSNorm`, rotary positions, and your `SwiGLU`. Show that it is causal, and that swapping two earlier tokens changes the output at the last position. Then do the same swap on a plain block with no position information at all. What does the last position's output do, and why?

<details>
<summary>Answer</summary>

Without position information the last position's output does not change. It attends over the *set* of earlier tokens, and a set has no order. With rotary positions the attention scores depend on how far back each token is, so the swap changes the result.

</details>

## 4. How big are the writes?

Write `write_sizes(block, x)` returning the norm of each sublayer's output relative to the stream it is added to. Compute it for a freshly initialized block of this course's GPT (`src/aicourse/tinygpt.py`), which initializes weights with a standard deviation of 0.02. Are the updates small compared with the stream? What does that mean for the model at the start of training?

## 5. Break position information

Build a two-block stack with no position information, and feed it a sequence and the same sequence reversed. Compare the outputs at the last position. Then add learned position embeddings and repeat. Relate what you see to lesson 4.11's memory task.

## 6. Read a real configuration

Here is a configuration in the style of a current open model. Without running anything, answer the questions.

```json
{"vocab_size": 32000, "hidden_size": 4096, "intermediate_size": 11008,
 "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
 "max_position_embeddings": 4096, "rms_norm_eps": 1e-05, "tie_word_embeddings": false}
```

1. What is the width of each attention head?
2. `intermediate_size` is not `4 × hidden_size`. What kind of feed-forward layer does that suggest?
3. What does `num_key_value_heads: 8` mean?
4. Roughly how many parameters is the embedding table, and is the output layer separate?

<details>
<summary>Answers</summary>

1. `4096 / 32 = 128`.
2. A gated layer such as SwiGLU: 11,008 is about `(2/3) × 4 × 4096`, the adjusted width from exercise 2.
3. Grouped-query attention: 32 query heads share 8 key and value heads, which shrinks the KV cache at inference.
4. `32,000 × 4,096 ≈ 131` million. `tie_word_embeddings` is false, so the output layer is a second matrix of the same size.

</details>

## 7. Stretch: the logit lens

Train this course's GPT (lesson 5.3), then for one prompt apply the final norm and output layer to the residual stream after *each* block, not only the last. At which depth does the correct next token first become the top prediction?
