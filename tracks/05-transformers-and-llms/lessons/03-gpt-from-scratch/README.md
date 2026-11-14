# 5.3 GPT from scratch

**Time:** about 5 hours. **Prerequisites:** 5.1, 5.2. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Assemble a decoder-only language model from embeddings, blocks and an output layer
- Write the training loop for next-token prediction and explain every line
- Generate text from a trained model
- Judge a language model by its behaviour as well as by its loss

## Why it matters

This is the lesson where the pieces become a language model. The model you train here has 391,008 parameters and runs on a laptop CPU in about a minute. The largest models have a few million times more parameters, and the code that defines them is the same in every way that matters: token embeddings, a stack of blocks, a final layer that scores every token in the vocabulary, and a loss that asks for the next token.

Once you have trained one, the rest of this track has something concrete to work on. Sampling (5.6), fine-tuning (5.8), distillation (5.9) and preference tuning (5.10) all start from this model.

## Concept

### The whole model

```
token IDs            (batch, time)
   │
token embedding + position embedding        (batch, time, d_model)
   │
block × n_layer                             same shape
   │
final LayerNorm
   │
output layer                                (batch, time, vocab_size)
```

The output at each position is a vector of **logits**, one score per token in the vocabulary. A softmax turns them into a probability distribution over the next token.

Two details are worth knowing:

- **Weight tying.** The output layer uses the same matrix as the token embedding. The vector that represents a token on the way in is also the vector that the final hidden state is compared with on the way out. It saves `vocab_size × d_model` parameters and usually helps.
- **A final normalization.** In a pre-norm model the residual stream is never normalized on its main path, so one last LayerNorm is applied before the output layer.

### The objective: predict the next token

Take a window of text as token IDs. The input is the window; the target is the same window shifted left by one:

```
input:   once  there  was   a     fox
target:  there was    a     fox   named
```

Position 1 sees "once" and must predict "there". Position 4 sees "once there was a" and must predict "fox". The causal mask (lesson 4.11) guarantees that no position can see its own answer. So a single sequence of 64 tokens gives 64 training examples in one forward pass, and a batch of 32 sequences gives 2,048. This is why transformers train so efficiently.

The loss is the cross-entropy (lesson 3.8) between the predicted distribution and the actual next token, averaged over all positions.

### What the loss number means

Before training, the weights are small and every token gets about the same probability. With a vocabulary of 512, the loss is `-ln(1/512) = ln(512) = 6.24`. Checking that the first loss is close to `ln(vocab_size)` is a quick test that the model is wired correctly.

**Perplexity** is `e^loss`: the number of equally likely tokens the model is, in effect, choosing between. A loss of 6.24 is a perplexity of 512, a blind guess. A loss of 0.48 is a perplexity of 1.6.

The loss cannot reach zero, because text contains real choices. In this lesson's corpus the animal in each story is picked at random from eight. A perfect model gives each one a probability of one eighth and pays `ln(8) = 2.08` at that token. Nothing can do better. A trained model's remaining loss is mostly this irreducible part.

### Generation

A language model generates by repeating one step:

1. Run the model on the tokens so far.
2. Take the logits at the **last** position.
3. Turn them into probabilities and pick a token.
4. Append it and go back to step 1.

This is called **autoregressive** generation. Each new token costs a forward pass, which is why output tokens are slower and more expensive than input tokens. Lesson 5.6 covers how to pick the token; here it is plain sampling with a temperature.

### The context window

The position embedding has a fixed number of rows, so the model can process at most `context` tokens at once. During generation, once the text is longer than that, only the most recent `context` tokens are fed in. Anything earlier is gone: the model has no other memory.

## Build it from scratch

The model is in [src/aicourse/tinygpt.py](../../../../src/aicourse/tinygpt.py), in the shared package because the rest of the track uses it. It is about 230 lines including the training loop. [gpt_training.py](gpt_training.py) trains it and measures it.

### The model

```python
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight          # weight tying

    def forward(self, tokens, targets=None):
        positions = torch.arange(tokens.shape[1])
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss
```

`Block` is lesson 5.2's block. The `reshape` flattens `(batch, time, vocab)` to `(batch × time, vocab)`, because cross-entropy treats every position as a separate classification.

### The data

```python
def get_batch(data, context, batch_size, generator):
    starts = torch.randint(0, len(data) - context - 1, (batch_size,), generator=generator)
    x = torch.stack([data[s:s + context] for s in starts])
    y = torch.stack([data[s + 1:s + context + 1] for s in starts])
    return x, y
```

The corpus is one long tensor of token IDs. A batch is a set of random windows from it, and `y` is `x` shifted by one. The corpus is the generated story set from `aicourse.tinytext`: 1,800 training stories, 87,313 tokens with a vocabulary of 512. The tokenizer is trained on the training part only, so nothing about the validation text leaks into it.

### The training loop

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
for step in range(steps):
    for group in optimizer.param_groups:
        group["lr"] = learning_rate_at(step, steps, learning_rate, warmup_steps)
    x, y = get_batch(train_data, model.config.context, batch_size, generator)
    _, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
```

It is lesson 4.5's loop with the three additions that are standard for transformers: AdamW, a learning rate that warms up and then decays along a cosine, and gradient clipping (all from lesson 4.6).

### Generation

```python
for _ in range(max_new_tokens):
    window = tokens[:, -self.config.context:]          # at most `context` tokens
    logits = self(window)[0][:, -1]                    # the last position predicts the new token
    probabilities = torch.softmax(logits / temperature, dim=-1)
    next_token = torch.multinomial(probabilities, 1)
    tokens = torch.cat([tokens, next_token], dim=1)
```

### Run it

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/03-gpt-from-scratch/gpt_training.py
```

```
87,313 training tokens, 9,668 validation tokens, vocabulary 512
an untrained model's loss would be ln(512) = 6.24

391,008 parameters, context 64
   step  train loss  val loss   name  pronoun  object
    500       1.071     0.557    53%      52%     31%
   1000       0.526     0.490    96%      96%     58%
   1500       0.469     0.473    99%      99%    100%
   2000       0.455     0.473   100%     100%    100%
```

A typical sample from the trained model reads like the corpus: a named animal lives somewhere, finds a coloured object, feels something about it and shares it with a friend. The exact numbers on your machine may differ in the last digit.

### What the model learned, and when

The three right-hand columns are the interesting part. The corpus has rules that hold across a whole story: the same name throughout, a pronoun that matches the name, and one object. `consistency_rates` generates 100 stories and checks each rule.

Read the table row by row:

- Between step 500 and step 1000 the validation loss falls from 0.557 to 0.490, a small change. Name consistency goes from 53% to 96%.
- Between step 1000 and step 1500 the loss moves by 0.017. Object consistency goes from 58% to 100%.

**A small difference in loss can be a large difference in behaviour.** The tokens that depend on long-range structure are a small share of all tokens, so getting them right barely moves the average, but they are exactly what a reader notices. This is the first appearance of an idea the course returns to in lesson 5.12 and Track 10: the loss tells you training is working, and only a measurement of behaviour tells you what the model can do.

The model also learns in an order. Local grammar comes first, then the name and pronoun, then the object, which is mentioned further apart.

### The loss depends on how much context a position has

```
loss at context position 1: 1.42, position 8: 0.55, position 64: 0.44
```

The first position in a window must predict from a single token, often from the middle of a story. Later positions have more to go on. The average loss mixes all of them.

### The context window is a hard limit

The same model trained with a context of 16 tokens:

```
val loss 0.585, name 30%, pronoun 30%, object 97%
```

The object is usually mentioned twice within 16 tokens, so that rule survives. The name appears at the start of the story and again 30 or more tokens later. With a window of 16 the model cannot see it when it needs it, and no amount of training fixes that. It guesses one of eight names, and is right by luck.

### Looking inside

The solutions file adds three small tools. The measured results:

- **The next-token distribution.** After `"mia the cat lived in a town. one day"` the model gives ` she` a probability of 1.00. After `"once there was a"` it spreads its probability over the eight animals at 0.12 to 0.16 each, which is the correct answer for a random choice.
- **The logit lens.** Reading a prediction from the residual stream after each block, for a prompt ending in "one day": before any block the stream predicts ` day`, the input token itself, as weight tying implies. After the first block it already predicts ` he`.
- **Overfitting one batch.** Training on four fixed sequences drives the loss to 0.01. Run this before any long training job; if it fails, there is a bug.

## In production

- **Real training is the same loop at scale.** Mixed precision, gradient accumulation, many GPUs, data streamed from disk in shards, and checkpoints (lesson 4.9). Lesson 5.5 covers what changes with scale.
- **`nanoGPT`** by Andrej Karpathy is the standard small reference implementation and is close to this lesson's code. Hugging Face `transformers` is what you will use for real models: `AutoModelForCausalLM.from_pretrained(...)` gives you this same structure with trained weights.
- **The KV cache.** The loop above re-runs the whole window for every new token. Real inference engines cache each layer's keys and values for the tokens already processed and compute only the new position. Track 9 builds this.
- **Validation loss is a training signal, not a product metric.** Teams track it to detect divergence and overfitting, and judge the model with task evaluations.
- **You will rarely train from scratch.** Pretraining a useful model costs far more than most teams can spend. The practical skills are choosing, prompting, fine-tuning and serving models. You train one from scratch once, here, so that none of those is a black box.

## Pitfalls

- **Targets not shifted.** If `y` equals `x`, the model learns to copy its input and the loss drops to zero almost at once. A loss that looks too good is a bug until proven otherwise.
- **Leaking the future.** A missing or wrong causal mask gives excellent training loss and useless generation.
- **Forgetting `model.eval()`** when measuring or generating, if the model uses dropout.
- **Judging by loss alone.** See the table above.
- **Overfitting a small corpus.** Trained for 3,000 steps instead of 2,000, this model's training loss keeps falling while its validation loss rises.
- **Feeding more than `context` tokens.** The position embedding has no row for them. Crop the input.
- **Comparing losses across tokenizers.** Loss per token depends on token size; use bits per character (exercise 1).

## Exercises

See [exercises.md](exercises.md). Solutions: [gpt_training_solutions.py](gpt_training_solutions.py).

## Quiz

1. What are the input and the target for one training sequence?
2. Why is the starting loss about `ln(vocab_size)`?
3. What is weight tying?
4. Why can the loss of a language model not reach zero?
5. During generation, which position's logits are used, and what happens when the text is longer than the context?
6. The validation loss improves by 0.02. Does that mean the model barely changed?

<details>
<summary>Answers</summary>

1. The input is a window of tokens; the target is the same window shifted by one, so each position predicts the token after it.
2. An untrained model gives every token roughly equal probability, `1/vocab_size`, and the loss is the negative log of that.
3. The output layer shares its weight matrix with the token embedding.
4. Text contains real choices. Where several continuations are possible, the best a model can do is assign each its true probability, which still costs loss.
5. The last position's. Only the most recent `context` tokens are fed in, so earlier text is forgotten.
6. No. In this lesson a change of that size took object consistency from 58% to 100%. Loss averages over all tokens, and the tokens that carry long-range structure are few.

</details>

## Interview questions

1. **Walk through the forward pass of a GPT.** Token and position embeddings, a stack of pre-norm blocks with causal attention, a final norm, an output layer producing logits over the vocabulary at every position.
2. **How is a language model trained?** Next-token prediction with cross-entropy; targets are inputs shifted by one; the causal mask lets every position train in parallel.
3. **Why is generation slower than processing a prompt?** A prompt is processed in one parallel pass; output is produced one token per forward pass. A KV cache avoids recomputing earlier positions.
4. **What is perplexity?** The exponential of the average loss: the effective number of equally likely choices per token.
5. **Your training loss is falling but generated text is poor. What do you check?** Validation loss for overfitting, the causal mask and target shift for leaks, the sampling settings, and behaviour-level evaluations, because loss hides long-range errors.
6. **What limits how far back a model can use information?** The context window. Anything outside it is not seen at all, however well the model is trained.
