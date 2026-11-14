# 5.2 The transformer block

**Time:** about 4 hours. **Prerequisites:** 4.7, 4.11. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Draw a transformer block and say what each part is for
- Explain the residual stream
- Compare learned, sinusoidal and rotary position schemes
- Count the parameters of a block and of a whole model from its configuration

## Why it matters

A large language model is the same block repeated: 12 times in GPT-2 small, a hundred or so in today's largest models. If you understand one block, you understand the architecture. The differences between model families are mostly choices inside this block (which normalization, which position scheme, which feed-forward layer), and reading a model card or a paper means recognising those choices.

Nothing here is new machinery. The block is assembled from lesson 4.11's attention and lesson 4.7's normalization and residual connections. This lesson is about how they fit together and why.

## Concept

### The block

```
        x  ───────────────┐
        │                 │
     LayerNorm            │
        │                 │
   self-attention         │
        │                 │
        +  ◄──────────────┘         x = x + attention(norm(x))
        │  ───────────────┐
     LayerNorm            │
        │                 │
       MLP                │
        │                 │
        +  ◄──────────────┘         x = x + mlp(norm(x))
        │
```

Two sublayers, each wrapped the same way: normalize, transform, add back. Input and output have the same shape, `(batch, time, d_model)`, so blocks stack freely.

### Two sublayers, two jobs

**Attention moves information between positions.** It is the only place in the block where one token can learn anything about another. After it, each position's vector has absorbed what it needs from its context.

**The MLP processes each position on its own.** It is a small two-layer network applied to every position separately, with identical weights: widen to four times `d_model`, apply a non-linearity (GELU), narrow back. No information crosses between tokens here.

A useful shorthand: attention *gathers*, the MLP *thinks*. Attention is where a pronoun finds its noun; the MLP is where the model works with what it has gathered. Research on model internals suggests much of a model's stored factual knowledge sits in the MLP layers, which hold about two thirds of each block's parameters.

### The residual stream

Read the two update lines again. Neither sublayer replaces `x`. Each one **reads** a normalized copy and **adds** its result to `x`.

So think of `x` as a running sum that flows straight through the whole model, from the embedding to the output: the **residual stream**. Every attention layer and every MLP, at every depth, reads from the stream and writes a small update back into it.

This view explains several things at once:

- **Gradients reach every layer** along the stream without passing through anything that squashes them (lesson 4.7).
- **Layers build on each other.** A later layer can read what an earlier one wrote.
- **An untrained block is nearly an identity.** Its updates start small, so depth does not scramble the input.
- **The final prediction is read from the stream.** The output layer turns the last position's vector into logits over the vocabulary.

### Pre-norm and post-norm

The original 2017 transformer normalized *after* adding: `x = norm(x + sublayer(x))`. Modern models normalize *before* the sublayer and leave the stream itself alone: `x = x + sublayer(norm(x))`.

The difference is exact and easy to show. Take a block whose sublayers output zero:

```
a block whose sublayers output zero:
   pre-norm  changes its input by 0.000
   post-norm changes its input by 1.179
```

In pre-norm, the stream passes through untouched. In post-norm, the normalization sits on the stream itself, so every block rescales everything that came before. Pre-norm keeps a clean, unmodified path through the whole depth, which makes deep models much easier to train, and it is what virtually all current LLMs use. A pre-norm model needs one final normalization before the output layer.

### Position information

Lesson 4.11 showed that attention ignores order unless told otherwise. There are three main ways to tell it.

**Learned absolute positions** (GPT-2, and this course's model). An embedding table with one vector per position, added to the token embeddings at the input. Simple and effective. It cannot handle sequences longer than the table.

**Sinusoidal positions** (the original transformer). The same idea with fixed vectors computed from sines and cosines, no parameters.

**Rotary position embedding, RoPE** (most current open models). Instead of adding a vector at the input, RoPE acts inside attention. It **rotates** each query and key vector by an angle proportional to its position, taking the dimensions in pairs. When a query at position `m` meets a key at position `n`, the rotations partly cancel, and what remains depends only on `m − n`.

The consequence, which is the whole point: attention scores depend on **relative** position. With the same content placed at every position:

```
RoPE: score between positions (2, 5), (7, 10) and (11, 14), all 3 apart:
   [1.1783, 1.1783, 1.1783]
```

"The word three places back" looks the same wherever it occurs in the sequence. That matches how language works, where relationships are mostly about relative distance, and it generalizes better across positions than absolute embeddings.

| | Learned absolute | Sinusoidal | Rotary |
|---|---|---|---|
| Where applied | Added to input embeddings | Added to input embeddings | Rotates queries and keys in every attention layer |
| Parameters | `context × d_model` | None | None |
| Encodes | Absolute position | Absolute position | Relative position |
| Used by | GPT-2, BERT | Original transformer | Most current open LLMs |

### The modern recipe

A current open-weight model's block differs from GPT-2's in a few standard substitutions:

| Component | GPT-2 (2019) | Typical now |
|---|---|---|
| Normalization | LayerNorm | RMSNorm (lesson 4.7) |
| Norm placement | Pre-norm | Pre-norm |
| Positions | Learned absolute | Rotary |
| Feed-forward | MLP with GELU | Gated: SwiGLU |
| Attention | Standard multi-head | Grouped-query, to shrink the KV cache |

The structure, two sublayers on a residual stream, is unchanged. Exercise 3 builds the modern variant.

### Counting parameters

A block's parameters, for model width `d`:

| Part | Formula | At d = 768 | Share |
|---|---|---|---|
| Attention: four `d × d` projections with biases | `4(d² + d)` | 2,362,368 | 33% |
| MLP: `d → 4d → d` with biases | `8d² + 5d` | 4,722,432 | 67% |
| Two layer norms | `4d` | 3,072 | 0% |
| **Total** | about `12d²` | **7,087,872** | |

Two things follow. A block's size is about `12d²`, so doubling the width quadruples it. And the number does **not** depend on context length: attention's cost grows with sequence length, but its parameter count does not.

A whole GPT-2-style model adds the token embedding (`vocabulary × d`), the position embedding (`context × d`) and a final norm. For GPT-2 small, with a vocabulary of 50,257, a context of 1,024, width 768 and 12 layers:

```
token embedding       38,597,376
position embedding       786,432
12 blocks             85,054,464
final norm                 1,536
total                124,439,808
```

That is the "124M" model, reproduced from four numbers. The output layer adds nothing because of **weight tying**: it reuses the token embedding matrix, which would otherwise cost another 38.6 million.

## Build it from scratch

[transformer_block.py](transformer_block.py), tested in [test_transformer_block.py](test_transformer_block.py):

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/02-the-transformer-block/transformer_block.py
```

The block is six lines:

```python
def forward(self, x):
    if self.pre_norm:
        x = x + self.attention(self.norm1(x))      # read from the stream, write a change back
        x = x + self.mlp(self.norm2(x))
    else:
        x = self.norm1(x + self.attention(x))
        x = self.norm2(x + self.mlp(x))
    return x
```

RoPE rotates each pair of dimensions by the position times a per-pair frequency:

```python
angle = torch.arange(time).unsqueeze(1) * frequency          # (time, d / 2)
cos, sin = torch.cos(angle), torch.sin(angle)
even, odd = x[..., 0::2], x[..., 1::2]
rotated[..., 0::2] = even * cos - odd * sin                  # a 2-D rotation of each pair
rotated[..., 1::2] = even * sin + odd * cos
```

It is applied to queries and keys only, and never to values.

The tests pin down each claim in this lesson:

- `test_mlp_treats_every_position_independently`: change one position's input, and only that position's MLP output changes.
- `test_attention_cannot_see_the_future`: change the last token, and no earlier output moves.
- `test_a_silent_pre_norm_block_is_the_identity`: the exact pre-norm versus post-norm difference above.
- `test_rotary_scores_depend_only_on_relative_position`: the same offset gives the same score at 17 different places.
- `test_block_parameter_formula_matches_the_real_count`: the formula equals PyTorch's count, and gives 7,087,872 at width 768.
- `test_explicit_block_matches_the_shared_implementation`: this lesson's explicit block and the compact one in `src/aicourse/tinygpt.py`, which later lessons use, produce the same output from the same weights.

A note on something that did not make it into the lesson. An earlier draft measured gradient size through stacks of pre-norm and post-norm blocks to show pre-norm's advantage. The numbers came out noisy and did not support a clean conclusion at initialization, so the lesson uses the exact identity-path property instead. When an experiment does not show what you expected, the honest options are to understand why or to leave the claim out.

## In production

- You will read these names in every model's configuration: `hidden_size` (`d_model`), `num_hidden_layers`, `num_attention_heads`, `intermediate_size` (the MLP's inner width), `max_position_embeddings`, and settings for the norm and position scheme.
- **Grouped-query attention** uses fewer key and value heads than query heads, which reduces the memory of the KV cache at inference (lesson 12.2).
- **Flash Attention** and similar kernels compute the same attention with far less memory traffic. `F.scaled_dot_product_attention` selects them automatically.
- **Width versus depth.** Parameters grow with the square of width and linearly with depth. Model families scale both.
- **Interpretability** work studies the residual stream directly: which directions in it carry which features, and which heads and MLPs write them. The "logit lens" applies the output layer to the stream at intermediate depths to watch a prediction form.

## Pitfalls

- **Forgetting the final normalization** in a pre-norm model.
- **Applying RoPE to values**, or to the residual stream. It belongs on queries and keys only.
- **Adding position embeddings and also using RoPE** without meaning to.
- **A context longer than the position table** with learned absolute positions: an index error, or silently wrong on some implementations.
- **Dropout left on at inference** (`model.eval()`).
- **Assuming parameter count scales with context length.** Compute does; parameters do not, apart from a learned position table.
- **Mixing up `d_model` and the MLP's inner width** when reading a configuration.

## Exercises

See [exercises.md](exercises.md). Solutions: [transformer_block_solutions.py](transformer_block_solutions.py).

## Quiz

1. What are the two sublayers of a block, and which one moves information between tokens?
2. What is the residual stream?
3. Write the pre-norm update for a sublayer. How does post-norm differ?
4. What does rotary position embedding rotate, and what property results?
5. Roughly how many parameters does a block of width `d` have, and what share is the MLP?
6. Why does weight tying save parameters?

<details>
<summary>Answers</summary>

1. Self-attention and the MLP. Only attention moves information between positions.
2. The running sum of vectors that flows through the whole model; every sublayer reads from it and adds its output to it.
3. `x = x + sublayer(norm(x))`. Post-norm applies the normalization after the addition, to the stream itself: `x = norm(x + sublayer(x))`.
4. The query and key vectors, by an angle proportional to position. Attention scores then depend on the relative distance between positions.
5. About `12d²`, of which about two thirds is the MLP.
6. The output layer uses the same matrix as the token embedding instead of a second `vocabulary × d` matrix.

</details>

## Interview questions

1. **Describe a transformer block.** Pre-norm, causal self-attention, residual add; pre-norm, MLP, residual add; shapes preserved; the roles of each sublayer.
2. **What is the residual stream and why does it matter?** A shared channel all layers read from and write to; gradient flow, compositionality across layers, near-identity at initialization.
3. **Pre-norm or post-norm?** Pre-norm keeps the stream unnormalized, giving a clean identity path and more stable training at depth; it needs a final norm.
4. **How do absolute and rotary position embeddings differ?** Added once at the input versus applied to queries and keys in each layer; absolute versus relative; extrapolation and generalization across positions.
5. **Estimate the parameter count of a model from its configuration.** Embeddings plus `n_layer × 12d²`, with weight tying; work an example.
6. **What changed between the 2017 transformer and current LLMs?** Decoder-only, pre-norm, RMSNorm, rotary positions, gated feed-forward layers, grouped-query attention; the two-sublayer residual structure did not.
