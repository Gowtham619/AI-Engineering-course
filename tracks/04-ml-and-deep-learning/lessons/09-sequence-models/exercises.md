# Exercises: 4.9 Sequence models

Solutions are in [sequence_models_solutions.py](sequence_models_solutions.py).

## 0. By hand

A one-unit RNN with no bias: `hₜ = tanh(0.5·xₜ + 0.8·hₜ₋₁)`, starting from `h₀ = 0`.

1. Compute `h₁`, `h₂`, `h₃` for inputs `1, 0, 0`. (`tanh 0.5 ≈ 0.462`, `tanh 0.370 ≈ 0.354`, `tanh 0.283 ≈ 0.276`.)
2. The input was non-zero only at step 1. What is happening to its trace in the hidden state?
3. An LSTM cell state is 2.0. The forget gate is 0.9 and the input gate is 0 for the next ten steps. What is the cell state after ten steps? What if the forget gate is 0.5?

<details>
<summary>Answers</summary>

1. `h₁ = tanh(0.5) ≈ 0.462`. `h₂ = tanh(0.8 × 0.462) = tanh(0.370) ≈ 0.354`. `h₃ = tanh(0.8 × 0.354) ≈ 0.276`.
2. It decays at every step: the memory of the first input fades as later steps overwrite it.
3. `2.0 × 0.9¹⁰ ≈ 0.70`. With 0.5: `2.0 × 0.5¹⁰ ≈ 0.002`. The forget gate's value decides how long anything is remembered.

</details>

## 1. Count parameters

Write `recurrent_parameters(kind, n_input, n_hidden)` for `"rnn"`, `"gru"` and `"lstm"`, matching PyTorch's layers. An LSTM has four times the parameters of a simple RNN of the same size. Where do the four come from?

## 2. A GRU cell

The **gated recurrent unit** has two gates and no separate cell state:

```
r = sigmoid(W_ir x + W_hr h)                reset gate
z = sigmoid(W_iz x + W_hz h)                update gate
n = tanh(W_in x + r * (W_hn h))             candidate state
h' = (1 − z) * n + z * h
```

Write `gru_cell` and check it against `nn.GRUCell`. Which term plays the role of the LSTM's additive cell-state path?

<details>
<summary>Answer</summary>

`z * h`. When the update gate `z` is near 1, the old state is copied forward almost unchanged, and its gradient with it. The same mechanism as the LSTM's forget gate, with one state vector instead of two.

</details>

## 3. Perplexity

Write `perplexity(model, tokens)` for the lesson's `CharLM`: the exponential of the mean cross-entropy when each position predicts the next. Compute it on a passage from the training text and on the same characters in shuffled order. Why is the first number close to 1, and why does that not mean the model is good?

<details>
<summary>Answer</summary>

The model has memorized a tiny, repetitive corpus, so it is nearly certain of each next character. A perplexity near 1 on training text measures memorization. Only perplexity on text the model has never seen says whether it has learned anything general, which is the train versus validation distinction from lesson 4.4.

</details>

## 4. Greedy generation

Write `greedy_generate(model, characters, prompt, length)` that always picks the most likely next character. Generate 200 characters from the prompt `"the "`. Then generate with the lesson's sampling `generate` using several seeds. Describe the difference. What does greedy generation tend to do on a long output?

<details>
<summary>Answer</summary>

Greedy output is deterministic and tends to fall into a loop, repeating the same sentence, because once it returns to a state it has been in, it makes the same choices again. Sampling varies between runs and wanders between the training sentences. This is the behaviour that temperature and nucleus sampling manage (lesson 3.6).

</details>

## 5. Padding

A batch holds sequences of lengths 4 and 2, padded to length 4. Write `last_real_state(states, lengths)` returning each sequence's hidden state at its last real token. What would `states[:, -1]` return for the second sequence, and why would a model trained that way perform badly?

## 6. Longer memory

Using `train_remember_first`, find the longest sequence length at which the LSTM with an open forget gate still reaches 95% accuracy in 400 steps. Then try to extend that length by changing one thing at a time: more training steps, a larger hidden size, a larger forget bias. What helps? What does the result suggest about a model that could look directly at the first token?

## 7. Stretch: a better language model

Train `CharLM` on a few thousand characters of real text of your choice. Hold out the last 10% and report perplexity on both parts after every 100 steps. Find the point where held-out perplexity stops improving. Generate text at temperatures 0.5, 1.0 and 1.5 by dividing the logits before the softmax.
