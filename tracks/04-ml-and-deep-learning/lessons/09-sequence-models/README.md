# 4.9 Sequence models

**Time:** about 4 hours. **Prerequisites:** 4.6, 4.7. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Explain how a recurrent network processes a sequence with a hidden state
- Describe the LSTM's gates and why its cell state preserves information
- Demonstrate the long-range dependency problem
- Train a small language model and generate text from it

## Why it matters

Language is a sequence, and so are audio, time series and code. Before transformers, recurrent networks were how sequences were modelled, and they introduce ideas you need: a model that carries state from one step to the next, training by predicting the next token, and generating by feeding outputs back in as inputs. The language model at the end of this lesson works the same way GPT does at the level of inputs and outputs; only the machinery inside differs.

The more important reason is historical in the useful sense. Recurrent networks have two limitations, and attention was invented to remove them. You will understand why transformers are built as they are only if you have seen what they replaced, and seen it fail.

## Concept

### The idea of recurrence

A fully connected or convolutional network takes a fixed-size input. A sentence can be any length. A **recurrent neural network** (RNN) handles that by processing one element at a time and keeping a **hidden state**, a vector that summarizes everything it has read so far:

```
h₀ = 0
for each token xₜ:
    hₜ = tanh( W_x · xₜ + W_h · hₜ₋₁ + b )
```

The new state mixes the current input with the previous state. Two properties:

- **The same weights are used at every step.** Like a convolution sharing a filter across positions, an RNN shares one cell across time. The parameter count does not depend on sequence length.
- **The final state has, in principle, seen everything.** To classify a sentence, read it all and classify from the last hidden state.

### Training: backpropagation through time

Unroll the loop and an RNN over 50 tokens is a 50-layer network in which every layer has the same weights. Training it is ordinary backpropagation through that unrolled graph.

And there the trouble starts. Lesson 4.7 showed what happens to a gradient that passes through many layers: it is multiplied by a factor at each one, and the product vanishes or explodes. In an RNN the factor is the *same* matrix at every step, so the effect is worse.

Measure it: the gradient of the final hidden state with respect to the first input.

| Sequence length | RNN | LSTM | LSTM, forget gate open |
|---|---|---|---|
| 5 | 1.2 × 10⁻¹ | 5.0 × 10⁻² | 4.0 × 10⁻¹ |
| 20 | 1.6 × 10⁻⁵ | 2.8 × 10⁻⁵ | 3.3 × 10⁻¹ |
| 50 | 1.7 × 10⁻¹³ | 1.1 × 10⁻¹¹ | 4.9 × 10⁻² |
| 100 | 0 | 4.7 × 10⁻²¹ | 5.6 × 10⁻² |

For the plain RNN, by 50 steps the first input has essentially no influence on the gradient. The network cannot learn that something at the start of a sequence matters for the end. This is the **long-range dependency problem**, the vanishing gradient in its sequence form.

The other two columns are explained next.

### LSTM

The **long short-term memory** network adds a second state, the **cell state** `c`, designed to carry information over long distances. It is updated only by scaling and adding:

```
cₜ = f · cₜ₋₁ + i · g
```

Three **gates** control it. Each is a vector of values between 0 and 1, computed from the current input and the previous hidden state:

| Gate | Question it answers |
|---|---|
| **Forget** `f` | How much of the old memory should be kept? |
| **Input** `i` | How much of the new candidate `g` should be written? |
| **Output** `o` | How much of the memory should be revealed as the hidden state? |

Look at the update along the cell state. If the forget gate is 1 and the input gate is 0, then `cₜ = cₜ₋₁`: the memory passes through a time step completely unchanged, and so does its gradient. This is the same idea as the residual connection in lesson 4.7, an additive path along which nothing is squashed, invented years earlier.

### What the table actually shows

A common simplification says "LSTMs solve the vanishing gradient problem". The middle column says otherwise: a freshly initialized LSTM loses the gradient almost as fast as the plain RNN.

The reason is in the formula. The gradient along the cell state is multiplied by the forget gate at each step. With default initialization the forget gates start around 0.5, and `0.5⁵⁰` is about 10⁻¹⁵.

The third column initializes the forget gate's bias to 3, which starts the gates near 0.95: "remember by default". Now the gradient survives 100 steps almost intact. This is a standard trick, and it shows that the architecture provides the *capacity* to remember, not the guarantee.

### A task that needs memory

Random sequences of four possible tokens. The label is the **first** token. To answer, a model must carry that one token across the entire sequence. Chance is 25%.

| Sequence length | RNN | LSTM | LSTM, forget gate open |
|---|---|---|---|
| 5 | 100% | 100% | 100% |
| 20 | 27.7% | 26.7% | 100% |
| 40 | 26.1% | 25.6% | 100% |
| 80 | 26.1% | 27.6% | 40.8% |

The accuracy table mirrors the gradient table exactly. Where the gradient reaches the first input, the model learns. Where it does not, the model stays at chance: no error, no warning, just a network that never finds the signal.

And the last row matters most. Even the well-initialized LSTM fails at 80 steps within this training budget. Gating pushes the limit out; it does not remove it.

### Next-token prediction

A **language model** predicts the next token given the previous ones. Training needs no labels: the text supplies them. For the text `"the cat"`:

| Input so far | Target |
|---|---|
| `t` | `h` |
| `th` | `e` |
| `the` | (space) |
| `the ` | `c` |

In practice the input is a window of the text and the target is the same window shifted by one position, so every position is a training example at once. The loss is cross-entropy over the vocabulary at each position (lesson 3.7).

**Generation** runs the model in a loop: predict a distribution over the next token, sample one (lesson 3.6), append it, and feed it back in. That loop is called **autoregressive** generation, and it is how every LLM produces text.

### Why recurrent networks were replaced

Two limitations, both structural:

1. **Long-range dependencies.** Information from early tokens must survive every intermediate step, squeezed through a fixed-size hidden state. Step 1 and step 80 are 79 transformations apart.
2. **No parallelism.** Step `t` needs the result of step `t − 1`. A sequence must be processed in order, so training cannot exploit the parallelism of GPUs across positions.

**Attention**, in lesson 4.11, addresses both. It connects any two positions directly, in one step, and it processes all positions at once.

## Build it from scratch

[sequence_models.py](sequence_models.py), tested in [test_sequence_models.py](test_sequence_models.py). Run it to reproduce both tables and train a language model:

```bash
uv run --group dl python tracks/04-ml-and-deep-learning/lessons/09-sequence-models/sequence_models.py
```

The RNN cell is one line, and the LSTM cell is the formulas above:

```python
gates = x @ w_ih.T + b_ih + h @ w_hh.T + b_hh
i, f, g, o = gates.chunk(4, dim=1)
i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
g = torch.tanh(g)
c = f * c + i * g               # keep some of the old, add some of the new
h = o * torch.tanh(c)
```

Both are tested against PyTorch's `nn.RNNCell` and `nn.LSTMCell` and match.

The character-level language model:

```python
class CharLM(nn.Module):
    def __init__(self, vocabulary, hidden=64):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, 32)
        self.lstm = nn.LSTM(32, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocabulary)

    def forward(self, tokens, state=None):
        states, state = self.lstm(self.embed(tokens), state)
        return self.out(states), state          # logits at every position
```

Embedding, a sequence layer, and a linear layer to vocabulary-sized logits. Replace the LSTM with a stack of transformer blocks and this is the outline of GPT.

Trained for 300 steps on a few repeated sentences:

```
character model: loss 3.34 -> 0.07 (28 characters)
sample: 'the quick brown fox jumps over the lazy dog sleeps in the sun. the quick fox runs th'
```

The starting loss of 3.34 is `ln 28 = 3.33`, uniform guessing over 28 characters, as lesson 4.7's first debugging check predicts. The sample is fluent because the model has memorized a tiny corpus; note that it splices two training sentences together ("the lazy dog sleeps"), which no training sentence says in that order after "jumps over". A language model recombines patterns; it does not look text up.

## In production

- **Transformers have replaced recurrent networks** for language. You are unlikely to train an LSTM for text today.
- **They remain in use** for some time-series and streaming problems, on small devices where memory is tight, and inside older speech systems. `nn.GRU` is a lighter gated cell with two gates (exercise 2).
- **The concepts carried over intact**: token embeddings, next-token prediction, teacher forcing (training on the true previous tokens rather than the model's own outputs), autoregressive sampling, and perplexity.
- **State-space and recurrent-style models** are an active research area again, because a model with a fixed-size state has a cost per token that does not grow with context length, unlike attention.
- **Gradient clipping** (lesson 4.7) was popularized by recurrent networks, where exploding gradients are routine. The training loop here uses it.
- **Padding and masking.** Real batches hold sequences of different lengths, padded to a common length. Anything that reads "the last position" must find each sequence's last *real* token (exercise 5). Transformers have the same issue and solve it with attention masks.

## Pitfalls

- **Assuming an LSTM remembers long contexts automatically.** Check gradient flow, and initialize the forget gate open.
- **Reading the padded final position** instead of the last real token.
- **Forgetting to carry the hidden state** between generation steps, so the model sees only one character of context.
- **Carrying the hidden state across unrelated sequences** in training without detaching it, which backpropagates through the whole history and exhausts memory.
- **Not clipping gradients.**
- **Judging a language model by fluent samples.** Low loss on text it has memorized says nothing about text it has not seen. Evaluate perplexity on held-out data.
- **`batch_first`.** PyTorch's recurrent layers default to `(time, batch, features)`. Set `batch_first=True` or shapes will be silently transposed.

## Exercises

See [exercises.md](exercises.md). Solutions: [sequence_models_solutions.py](sequence_models_solutions.py).

## Quiz

1. What does an RNN's hidden state represent?
2. Why does the number of parameters in an RNN not depend on sequence length?
3. What is the long-range dependency problem, and what causes it?
4. What does the LSTM's forget gate control, and why does its initial value matter?
5. How are the targets for a language model obtained?
6. Name the two structural limitations of recurrent networks that attention addresses.

<details>
<summary>Answers</summary>

1. A summary of everything in the sequence read so far.
2. The same cell, with the same weights, is applied at every time step.
3. A network cannot learn relationships between distant positions, because the gradient linking them is a product of many per-step factors and vanishes.
4. How much of the cell state is kept from one step to the next. The gradient along the cell state is multiplied by it at every step, so values near 0.5 erase long-range signal and values near 1 preserve it.
5. From the text itself: the target at each position is the next token.
6. Information between distant positions must pass through every intermediate step; and steps must be computed in order, preventing parallelism across positions.

</details>

## Interview questions

1. **How does an RNN work, and what is its main weakness?** A hidden state updated per token with shared weights; vanishing and exploding gradients through time make long-range dependencies hard to learn; sequential computation prevents parallelism.
2. **Explain the LSTM.** A cell state updated additively under forget, input and output gates; the additive path lets gradients persist; note the dependence on forget-gate values.
3. **Why did transformers replace RNNs?** Direct connections between all positions in one step, and parallel computation over positions; at the cost of computation that grows with the square of sequence length.
4. **What is teacher forcing?** Training with the true previous tokens as input rather than the model's own predictions; efficient and stable, but at inference the model sees its own outputs, a mismatch called exposure bias.
5. **How does a language model generate text?** Autoregressively: predict a distribution for the next token, sample, append, repeat, with a sampling strategy controlling randomness.
6. **Where might you still choose a recurrent model?** Streaming data with strict memory limits, small on-device models, or long sequences where a constant cost per step matters.
