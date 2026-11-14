# 5.8 Fine-tuning

**Time:** about 5 hours. **Prerequisites:** 5.3, 5.5. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Decide whether a problem calls for fine-tuning, prompting or retrieval
- Build an instruction dataset and compute the loss on the right tokens
- Implement LoRA and explain why it works
- Explain QLoRA, catastrophic forgetting and how to limit it

## Why it matters

Fine-tuning is how a general model becomes good at your specific task. It is also the most over-prescribed tool in applied AI. Teams fine-tune when a better prompt or retrieval would have done, and then own a model they must retrain and evaluate forever.

Used in the right place it is powerful: a small fine-tuned model can match a large prompted one on a narrow task at a fraction of the cost and latency. And one technique, LoRA, changed the economics, by letting you adapt a model with thousands of times fewer trainable numbers. This lesson builds it from scratch and measures what it buys.

## Concept

### Fine-tune, prompt or retrieve?

| The model fails because | Use | Why |
|---|---|---|
| It was not told clearly what to do | **Prompting** (Track 6) | Fastest and cheapest to change |
| It lacks facts: your documents, recent events | **Retrieval** (Track 7) | Facts change; retrieved text can be updated and cited |
| It knows what to do but not *how you want it done*: format, tone, a domain's conventions, a narrow skill | **Fine-tuning** | Behaviour is learned from examples |
| It is too slow or too costly at your volume | **Fine-tune a smaller model** | Lesson 5.7 |

Fine-tuning teaches behaviour, not facts. A model fine-tuned on your product manual will sound like the manual and still misquote it. Try prompting first, add retrieval if facts are missing, and fine-tune when you have evidence that neither is enough and you have a few hundred good examples.

### The instruction dataset

Fine-tuning data is a list of examples of the behaviour you want: a prompt and the ideal response.

```
prompt:   lily the dog lived in a forest. one day she found a yellow kite. question: what did lily find? answer:
response:  kite
```

For chat models the same thing is written as messages, and the model's chat template (lesson 5.1) turns it into tokens.

Quality matters more than quantity. A few hundred correct, consistent, varied examples beat thousands of noisy ones. The model will copy everything consistent in your data, including its mistakes and its formatting quirks.

### Which tokens to learn from

The loss is still next-token cross-entropy. But the prompt is *given*: you do not need the model to learn to write prompts. So the loss is computed **only on the response tokens**. Prompt positions are masked out of the loss.

This is a small detail with a large effect, measured below.

### Full fine-tuning

Continue training all the weights on the new data, at a lower learning rate than pretraining. It is the most flexible method and has three costs:

- **Memory.** Training needs the weights plus gradients and optimizer state for every weight: several times the memory of inference.
- **Storage.** Every fine-tuned variant is a full copy of the model.
- **Catastrophic forgetting.** The model gets better at the new task and worse at everything else, because nothing in the new loss asks it to stay good at the old.

### LoRA

**Low-rank adaptation** freezes the pretrained weights and learns a small correction beside them. For a weight matrix `W` of shape `(out, in)`:

```
output = W x + (alpha / r) · B A x
```

`A` has shape `(r, in)` and `B` has shape `(out, r)`, where the rank `r` is small: 4, 8, 16. Only `A` and `B` are trained.

The numbers: for a 4096 × 4096 matrix, `W` has 16.8 million weights. With `r = 8`, `A` and `B` together have `8 × (4096 + 4096) = 65,536`: 0.4% as many.

Three details:

- **`B` starts at zero.** So `B A` is zero and the model begins exactly as the pretrained model. Training moves away from that point gradually.
- **`alpha / r` scales the update.** A common setting is `alpha = 2r`. It lets you change the rank without retuning the learning rate much.
- **After training, merge.** `W' = W + (alpha / r) · B A` is an ordinary matrix of the same shape. The merged model has no extra layers and no extra latency.

Why does a low-rank correction suffice? The claim, supported by experiment, is that adapting a pretrained model to a task changes its weights in only a few directions. The pretrained model already has the features. The task needs them recombined.

What LoRA buys in practice:

- **Memory.** Gradients and optimizer state only for the adapter.
- **Storage.** An adapter is megabytes. One base model can serve many adapters, one per customer or task.
- **Less forgetting**, and the base model is untouched: remove the adapter and you have the original back.

### QLoRA

QLoRA loads the frozen base model in 4-bit precision and trains a LoRA adapter on top in normal precision. The base weights are only read, so they can be compressed. Rough arithmetic for an 8-billion-parameter model:

| Method | Memory for weights and optimizer |
|---|---|
| Full fine-tuning, 16-bit weights | 112 GB |
| LoRA, 16-bit base | 16 GB |
| QLoRA, 4-bit base | 4 GB |

Activations add to each. The last row is why an 8B model can be fine-tuned on one consumer GPU.

### Hyperparameters that matter

- **Learning rate.** For full fine-tuning, lower than pretraining, around `1e-5` to `5e-5` for large models. For LoRA, higher, around `1e-4` to `3e-4`, because its weights start from nothing.
- **Rank and which layers.** Rank 8 to 16 on the attention projections is a common start. Adapting more layers usually helps more than raising the rank.
- **Epochs.** One to three passes. Small datasets overfit quickly; watch a held-out set.
- **Data.** Still the most important setting.

## Build it from scratch

[fine_tuning.py](fine_tuning.py) pretrains lesson 5.3's model on stories and then teaches it a task in a format it has never seen: answering a question about a short story.

### Loss on the answer only

```python
targets = tokens[1:]
if answer_only:
    targets = [IGNORE] * (n_prompt - 1) + targets[n_prompt - 1:]
```

`IGNORE` is -100, the value `F.cross_entropy` skips. Padding gets the same treatment. Padding goes on the right, where the causal mask guarantees no real token can see it.

### LoRA in 15 lines

```python
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16.0):
        super().__init__()
        self.base, self.scale = base, alpha / r
        for parameter in base.parameters():
            parameter.requires_grad = False                     # freeze W
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))    # zero: start as the base model

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

    def merged(self):
        layer = copy.deepcopy(self.base)
        layer.weight.data += self.scale * (self.B @ self.A)
        return layer
```

`add_lora` freezes the model and wraps the four attention projections in every block. The tests check the properties that matter: the wrapped model's output equals the base model's before training, only `A` and `B` receive gradients, the merged layer computes the same function, and the difference between merged and base weights has rank exactly `r`.

### The experiment

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/08-fine-tuning/fine_tuning.py
```

Three ways to learn the task, with 50 and with 200 training examples, each for 400 steps. Accuracy is exact match on 200 held-out questions. "Story loss" is the loss on the original story corpus: how much of the pretraining survives.

```
training examples  method                      trainable  task accuracy  story loss
                0  base model, no tuning               0           0.0%       0.473
               50  from scratch on the task      391,008          27.0%      10.176
               50  full fine-tuning              391,008          43.0%       2.924
               50  LoRA, rank 8                   18,432          43.5%       2.611
              200  from scratch on the task      391,008          85.5%      12.057
              200  full fine-tuning              391,008          83.0%       5.268
              200  LoRA, rank 8                   18,432          88.5%       1.944

the LoRA adapter is 18,432 numbers, 4.5% of the model
accuracy before merging 88.5%, after merging 88.5%, parameters after merging 391,008
```

What this shows:

- **The base model scores 0%.** It has never seen "question:" or "answer:" and continues the story instead.
- **Pretraining matters most when data is scarce.** With 50 examples, starting from the pretrained model scores 43% against 27% from scratch.
- **With 200 examples the three are close.** The gaps are within the noise: 200 test questions give a margin of about ±5 points (lesson 3.9). This task is simple enough that 200 examples nearly suffice on their own. On real tasks with real models the gap between pretrained and from-scratch is far larger; be aware that a toy can understate it.
- **LoRA matches full fine-tuning with 4.5% of the trainable weights.** On real models the fraction is nearer 0.1%.
- **Forgetting.** Full fine-tuning on 200 examples takes the story loss from 0.47 to 5.27: the model can barely write stories any more. LoRA's is 1.94. Neither is free. But the LoRA base model is intact: drop the adapter and the story loss is 0.473 again.

### Three more measurements

From the solutions file:

**Rank.**

```
  rank  1:  2,304 trainable, accuracy 54.0%
  rank  2:  4,608 trainable, accuracy 58.5%
  rank  4:  9,216 trainable, accuracy 87.5%
  rank  8: 18,432 trainable, accuracy 93.5%
  rank 16: 36,864 trainable, accuracy 96.5%
```

Too low a rank cannot express the change. Beyond a point, more rank buys little. (Rank 8 scores 93.5% here and 88.5% above: same settings, different random initialization of `A`. That five-point spread is the noise level of this experiment.)

**What the loss covers.** Same adapter, same data: with the loss on the answer only, 93.5%. With the loss on the whole sequence, 53.0%. When the prompt is included, most of the gradient is spent learning to reproduce stories and questions, and only a token or two per example teaches the actual task.

**Replay.** Full fine-tuning again, but each step also includes a batch of the original story data: task accuracy 84.0% and story loss 0.478, against 83.0% and 5.268 without. Mixing in old data removes the forgetting almost entirely at no cost to the new task.

### A note on the first attempt

The first LoRA run used rank 4 on the query and value projections only, with the same learning rate as full fine-tuning. It scored 46% where full fine-tuning scored 80%. Raising the rank to 8, adapting all four attention projections and tripling the learning rate produced the results above. LoRA is not automatically as good as full fine-tuning. Its defaults need checking against a full fine-tune or a known result.

## In production

- **Libraries.** Hugging Face `peft` implements LoRA and QLoRA: `get_peft_model(model, LoraConfig(r=16, target_modules=[...]))`. `bitsandbytes` provides 4-bit loading. `trl`'s `SFTTrainer` and Unsloth wrap the training loop.
- **Hosted fine-tuning.** Several providers fine-tune their models for you from a file of examples. You get less control and no infrastructure to run.
- **Evaluate before and after.** Hold out a test set before you start. Compare the tuned model with the base model *and* with the base model plus your best prompt. Fine-tuning must beat the prompt to be worth owning.
- **Check for regressions** on general behaviour, not only the target task.
- **Data preparation is most of the work.** Deduplicate, fix labels, balance the kinds of example, and remove anything you would not want the model to repeat, including personal data.
- **Adapters as a deployment unit.** Serving systems can hold one base model in memory and swap adapters per request.
- **Tuned models go stale.** When the base model is replaced by a newer one, the adapter does not transfer. Keep the dataset and the training script; they are the real asset.

## Pitfalls

- **Fine-tuning to add knowledge.** Use retrieval. Fine-tuning on documents produces a model that sounds informed and gets details wrong.
- **Fine-tuning before trying a good prompt.**
- **Computing the loss on the prompt.** Measured above: 53% against 93.5%.
- **The wrong chat template** for the base model during training or inference.
- **No held-out set**, or one that overlaps the training data.
- **Too high a learning rate for full fine-tuning**, which wipes out the pretraining; too low a rate for LoRA, which then underfits.
- **Assuming LoRA cannot forget.** The merged model does forget. What is preserved is the separate base.
- **Small, inconsistent datasets.** The model learns the inconsistency.

## Exercises

See [exercises.md](exercises.md). Solutions: [fine_tuning_solutions.py](fine_tuning_solutions.py).

## Quiz

1. A model gives wrong answers about your company's refund policy. Should you fine-tune?
2. Why is the loss computed only on response tokens?
3. In LoRA, what are the shapes of `A` and `B`, and why does `B` start at zero?
4. What does merging do?
5. What is catastrophic forgetting, and name two ways to limit it.
6. What does QLoRA add to LoRA?

<details>
<summary>Answers</summary>

1. No. That is missing knowledge. Put the policy in the prompt or retrieve it.
2. The prompt is supplied at inference, so learning to generate it wastes the training signal and dilutes the task.
3. `A` is `(r, in)`, `B` is `(out, r)`. With `B` zero the update is zero, so training starts from exactly the pretrained model.
4. It adds `(alpha / r) · B A` into the frozen weight, giving a normal model with no extra layers or latency.
5. Losing earlier abilities while learning a new task. Limit it with LoRA or other adapters that leave the base untouched, by mixing in original data, with a lower learning rate, or with fewer steps.
6. The frozen base model is loaded in 4-bit precision, which cuts memory several times.

</details>

## Interview questions

1. **When would you fine-tune instead of using retrieval or prompting?** For behaviour, style, format or a narrow skill with consistent examples available; or to move a task to a smaller, cheaper model. Not for facts.
2. **Explain LoRA.** Freeze the weights; learn a low-rank update `B A` scaled by `alpha / r` on chosen layers; initialize `B` to zero; merge after training.
3. **Why does LoRA work with so few parameters?** Task adaptation appears to lie in a low-dimensional subspace of weight changes; the pretrained features are reused.
4. **How would you build a fine-tuning dataset?** Collect real inputs, write or curate ideal outputs, keep format and policy consistent, deduplicate, hold out a test set, start with a few hundred examples and grow where evaluation shows gaps.
5. **Your fine-tuned model got worse at general questions. Why, and what do you do?** Catastrophic forgetting; use an adapter, mix in general data, lower the learning rate or train for fewer steps, and add a general regression set to evaluation.
6. **How do you know the fine-tune was worth it?** It beats the base model with the best available prompt on a held-out set by more than the noise, at acceptable cost, without regressions.
