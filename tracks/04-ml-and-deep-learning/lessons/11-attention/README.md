# 4.11 Attention

**Time:** about 4 hours. **Prerequisites:** 3.1, 3.6, 4.9, 4.10. **Needs:** `uv sync --group dl` for the PyTorch parts.

**After this lesson you can:**

- Compute scaled dot-product attention by hand and explain every term in its formula
- Apply causal and padding masks
- Build multi-head attention
- Explain what attention has that recurrent networks lack, what it lacks, and what it costs

## Why it matters

Attention is the operation at the centre of every transformer, and so of every large language model. Each time a model produces a token, every layer runs this computation to decide which earlier tokens matter for the current one. If you understand attention precisely, including the shapes, you understand most of what a transformer does; lesson 5.2 assembles the rest around it.

It is also the answer to the two problems lesson 4.9 ended on: information between distant tokens had to survive every step in between, and positions had to be processed one at a time. Attention removes both.

## Concept

### A soft lookup

A dictionary lookup takes a **query**, finds the entry whose **key** matches it exactly, and returns that entry's **value**.

Attention is a lookup in which matching is a matter of degree. The query is compared with *every* key, each comparison gives a score, and the result is a **weighted average of all the values**, with more weight on the better matches.

1. **Score** each key against the query with a dot product. Lesson 3.1: a dot product is large when two vectors point the same way.
2. **Normalize** the scores into weights that sum to 1, with softmax (lesson 3.6).
3. **Average** the values using those weights.

```
weights = softmax( Q Kᵀ / √d )
output  = weights · V
```

That is the whole operation. There are no parameters in it; the learning happens in what produces the queries, keys and values.

### Worked example

Three stored items and one query, in two dimensions:

```
keys:    k₁ = [1, 0]    k₂ = [0, 1]    k₃ = [1, 1]
values:  v₁ = 10        v₂ = 20        v₃ = 30
query:   q  = [4, 0]
```

Scores, the dot products: `q·k₁ = 4`, `q·k₂ = 0`, `q·k₃ = 4`.

Divide by `√d = √2`: `2.83, 0, 2.83`.

Softmax: `e^2.83 ≈ 16.9`, `e⁰ = 1`, so the weights are `16.9 / 34.8, 1 / 34.8, 16.9 / 34.8` = `0.486, 0.029, 0.486`.

Output: `0.486 × 10 + 0.029 × 20 + 0.486 × 30 = 20.0`.

The query points along the first axis, so it matches `k₁` and `k₃` equally and `k₂` hardly at all. The result blends the first and third values.

### Why divide by √d

A dot product of two `d`-dimensional vectors is a sum of `d` terms, so its typical size grows like `√d`. For large `d`, unscaled scores would be large, and a softmax over large numbers puts nearly all its weight on one entry (the low-temperature behaviour of lesson 3.6). Its gradients then vanish. Dividing by `√d` keeps the scores at a steady scale whatever the dimension.

### Self-attention

In a transformer, the queries, keys and values all come from the **same sequence**. Every token asks a question of every token, itself included, and receives a blend of what they hold.

For a sequence of `n` token vectors this produces an `n × n` matrix of weights: row `i` says how much token `i` draws from each token. The output is a new sequence of `n` vectors, each now informed by its context.

This is what lesson 4.10 said was missing. A static embedding gives "bank" one vector. After self-attention, the vector for "bank" has absorbed information from "river" or from "money" elsewhere in the sentence. **Attention is how embeddings become contextual.**

In practice the queries, keys and values are three different learned linear projections of the token vectors:

```
Q = X W_Q        "what am I looking for?"
K = X W_K        "what do I contain?"
V = X W_V        "what do I pass on if selected?"
```

Those three matrices are attention's parameters.

### What attention fixes

Compare with the recurrent network:

| | Recurrent network | Self-attention |
|---|---|---|
| Path between positions 1 and 80 | 79 steps, each one squashing the signal | 1 step, direct |
| Computing all positions | One after another | All at once |
| What limits memory | A fixed-size hidden state | Nothing: every earlier token is available |

The task from lesson 4.9: random sequences of four tokens, and the label is the first token. There, the best LSTM reached 100% at lengths 20 and 40 and fell to 41% at length 80.

| Sequence length | One attention layer | Same, without position information |
|---|---|---|
| 20 | 100% | 34.8% |
| 80 | 100% | 28.5% |
| 200 | 100% | 25.9% |

With attention the length is irrelevant: the last position looks straight at the first. Inspecting the trained model confirms it. Of its two heads, one puts a weight of 1.00 on position 0 when reading from the last position, where a uniform spread over 200 positions would be 0.005.

### What attention lacks: order

The second column of that table is at chance. That is not a bug in the experiment. It is a property of attention.

The operation compares vectors and averages them. Nowhere does position enter. Shuffle the input tokens and the outputs are the same vectors, shuffled the same way. Self-attention treats a sequence as an unordered set. A model built on it cannot tell "the dog chases the cat" from "the cat chases the dog", and it certainly cannot find "the first token".

So position must be supplied explicitly. The simplest way is a **positional embedding**: a learned vector for each position, added to the token embedding before attention. Then a query can express "I am looking for position 0". Lesson 5.2 covers the alternatives, including the rotary scheme most current models use.

### Masks

Sometimes a position must be prevented from looking at certain others. A **mask** sets the scores of forbidden pairs to negative infinity before the softmax, which makes their weights exactly zero.

**Causal mask.** A language model predicts the next token, so position `i` must not see positions after `i`; otherwise it would simply read the answer. The mask is a lower triangle:

```
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

Row `i` is what position `i` may attend to. This is what makes a model **autoregressive**, and it has a useful consequence for training: because each position sees only its past, one forward pass over a sequence produces a valid next-token prediction at *every* position at once.

**Padding mask.** Sequences in a batch are padded to a common length. The padding positions carry no information and must be masked out as keys.

### Multi-head attention

One attention operation computes one set of weights: one way of relating tokens. Language has many relationships at once: which noun a pronoun refers to, which verb a subject belongs to, what the preceding word was.

**Multi-head attention** runs several attention operations in parallel. Each **head** has its own query, key and value projections, works in a smaller subspace, and produces its own weights. Their outputs are concatenated and passed through a final linear layer.

With model dimension 512 and 8 heads, each head works in 64 dimensions. The total cost is about the same as one full-width head; what is gained is several different views of the context.

### What it costs

Self-attention computes a score for every pair of positions: `n²` scores. Doubling the context length quadruples that. At 100,000 tokens there are ten billion pairs per head per layer.

That quadratic growth is the price of direct access between all positions. It is why context windows are limited, why long prompts cost more than proportionally in compute, and why a great deal of engineering goes into making attention cheaper, including the key-value cache you will build in lesson 12.2.

## Build it from scratch

[attention.py](attention.py), tested in [test_attention.py](test_attention.py). Run it:

```bash
uv run --group dl python tracks/04-ml-and-deep-learning/lessons/11-attention/attention.py
```

The core operation, in NumPy, is four lines:

```python
scores = queries @ keys.T / math.sqrt(queries.shape[-1])     # (n_queries, n_keys)
if mask is not None:
    scores = np.where(mask, scores, -np.inf)
weights = softmax(scores, axis=-1)
return weights @ values, weights
```

Multi-head attention in PyTorch is mostly reshaping. The one new idea is splitting the last dimension into heads and moving the head axis forward, so that every head's attention is computed in the same batched matrix multiplication:

```python
def _split(self, x):                     # (batch, time, d_model) -> (batch, heads, time, d_head)
    batch, time, _ = x.shape
    return x.view(batch, time, self.n_heads, self.d_head).transpose(1, 2)

q, k, v = self._split(self.query(x)), self._split(self.key(x)), self._split(self.value(x))
scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)          # (batch, heads, time, time)
if mask is not None:
    scores = scores.masked_fill(~mask, float("-inf"))
weights = torch.softmax(scores, dim=-1)
mixed = weights @ v                                                # (batch, heads, time, d_head)
merged = mixed.transpose(1, 2).reshape(batch, time, d_model)
return self.out(merged)
```

Follow the shapes in the comments. Shape errors in exactly these lines are the most common bug when implementing a transformer.

The tests check each claim in this lesson:

- The NumPy function agrees with `torch.nn.functional.scaled_dot_product_attention`, and `MultiHeadAttention` agrees with `nn.MultiheadAttention` when given the same weights, with and without a causal mask.
- `test_self_attention_has_no_sense_of_order`: permuting the input permutes the output identically.
- `test_with_a_causal_mask_changing_a_later_token_does_not_change_earlier_outputs`: alter the last token, and with the mask the first four outputs are unchanged; without it they all change.
- `test_scaling_keeps_scores_from_growing_with_dimension`: after dividing by `√d`, scores have a standard deviation near 1 for dimensions 16, 256 and 4,096.
- `test_attention_solves_the_long_memory_task_that_defeated_the_lstm` and `test_without_position_information_the_task_is_impossible`: the two columns of the table.

## In production

- **`torch.nn.functional.scaled_dot_product_attention`** is the function to use. It selects optimized implementations such as Flash Attention, which compute the same result with far less memory.
- **Decoder-only models** (GPT, Claude, Llama) use causal self-attention throughout. **Encoder models** (BERT, and most embedding models) use unmasked self-attention, so every token sees the whole text. **Encoder-decoder models** add **cross-attention**, where queries come from the output being generated and keys and values from the encoded input (exercise 3).
- **The KV cache.** During generation, keys and values for earlier tokens do not change, so they are stored and reused; only the new token's query is computed (lesson 12.2). This is why output tokens are generated quickly after a slower first one.
- **Attention weights are not explanations.** A heat-map of weights shows where information was drawn from in one head of one layer. It is suggestive and often misleading as an account of why a model produced an answer.
- **Efficiency variants**: grouped-query attention shares keys and values across heads to shrink the cache; sliding-window and sparse attention restrict which pairs are computed.
- **Long contexts degrade.** A model may be allowed 200,000 tokens and still attend unevenly across them. Position in the context affects what gets used, which is why context engineering (lesson 6.5) matters.

## Pitfalls

- **Forgetting positional information.** The model trains, and cannot use word order.
- **Forgetting the causal mask** in a language model. Training loss falls to near zero because the model reads the answer, and generation is nonsense.
- **Mask conventions.** Some APIs use `True` for "may attend" and others for "masked out". PyTorch's `nn.MultiheadAttention` uses the opposite convention from this lesson's code. Check every time.
- **Masking after the softmax** instead of before. The weights no longer sum to 1.
- **A row that is entirely masked.** The softmax of all negative infinities is not a number. Make sure every position can attend to at least itself.
- **Shape errors when splitting and merging heads.** `transpose` then `view` fails on non-contiguous memory; use `reshape`.
- **Softmax over the wrong axis.** It must be over the keys, the last axis.
- **Reading attention maps as reasoning.**

## Exercises

See [exercises.md](exercises.md). Solutions: [attention_solutions.py](attention_solutions.py).

## Quiz

1. What are the three steps of attention?
2. Why are the scores divided by `√d`?
3. In self-attention over 50 tokens, what is the shape of the weight matrix, and what does row 7 mean?
4. What does a causal mask do, and why does a language model need it?
5. Why does a transformer need positional information?
6. How does the cost of self-attention grow with sequence length?

<details>
<summary>Answers</summary>

1. Score each key against the query with a dot product, turn the scores into weights with a softmax, and take the weighted average of the values.
2. Dot products grow with dimension, and large scores push the softmax towards a single entry with vanishing gradients; scaling keeps them steady.
3. `50 × 50`. Row 7 holds the weights with which token 7 draws on each of the 50 tokens, and sums to 1.
4. Prevents each position from attending to later positions, so that predicting the next token cannot use the token itself.
5. Attention is unaffected by the order of its inputs, so without added position information the model cannot distinguish orderings.
6. Quadratically: it computes a score for every pair of positions.

</details>

## Interview questions

1. **Explain self-attention.** Queries, keys and values as projections of the same sequence; scaled dot-product scores; softmax weights; weighted sum of values; a contextual vector per token.
2. **Why multiple heads?** Several relationships captured in parallel in different subspaces, at roughly the cost of one head.
3. **Why did attention replace recurrence?** A direct, one-step path between any two positions, and parallel computation over positions; at quadratic cost in sequence length and with no inherent sense of order.
4. **What is a causal mask, and what happens without it?** Lower-triangular masking of scores; without it the model sees future tokens during training and fails at generation.
5. **What is the computational complexity of attention, and how is it reduced?** `O(n² d)`; KV caching at inference, optimized kernels, sparse or windowed attention, and shorter contexts through retrieval and compaction.
6. **How does a transformer know word order?** Positional information added to or mixed into the token representations: learned or sinusoidal embeddings, or relative schemes such as rotary embeddings.
7. **Encoder, decoder, and cross-attention: what differs?** Unmasked self-attention, causal self-attention, and attention whose queries come from one sequence and keys and values from another.
