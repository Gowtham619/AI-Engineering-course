# 4.7 Training deep networks

**Time:** about 4 hours. **Prerequisites:** 3.3, 3.8, 4.4, 4.6. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Explain why naive deep networks fail to train, in terms of signal and gradient scale
- Choose a weight initialization for a given activation
- Describe what normalization layers and residual connections do, and why transformers have both
- Debug a training run systematically from its first loss value and its curves

## Why it matters

For decades, networks with more than a few layers simply did not train. The mathematics of lesson 3.4 was known; the networks were stuck anyway. What changed was a small set of techniques, each addressing one specific failure: proper initialization, normalization layers and residual connections. They are why a transformer with a hundred layers trains at all.

Every modern architecture is built from these pieces. A transformer block is "normalize, apply attention, add the result back to the input; normalize, apply a feed-forward layer, add back." After this lesson that sentence describes design decisions you understand.

The second half is about debugging. A neural network that is implemented wrongly rarely crashes. It trains, badly. The checks in this lesson are how you tell a bug from a hard problem.

## Concept

### The problem: products of many factors

A forward pass multiplies the input by one weight matrix after another. A backward pass multiplies the gradient by one local derivative after another (lesson 3.3). In a deep network that is a product of many factors.

If each factor is a little below 1, the product shrinks towards zero exponentially with depth. If each is a little above 1, it explodes. `0.9³⁰ ≈ 0.04`. `1.1³⁰ ≈ 17`. `0.5³⁰` is about a billionth.

- **Vanishing**: early layers receive essentially no gradient and never learn.
- **Exploding**: values overflow to infinity and the loss becomes `NaN`.

The three techniques below all work by keeping these products close to 1.

### Initialization

Weights start random. Their *scale* decides what happens to a signal passing through the layers. Push random data through 20 ReLU layers of width 256 and measure the standard deviation of the activations:

| Initial weight scale | After layer 1 | Layer 5 | Layer 10 | Layer 20 |
|---|---|---|---|---|
| Small (0.01) | 0.093 | 1.4 × 10⁻⁵ | 2.9 × 10⁻¹⁰ | 9.1 × 10⁻²⁰ |
| Large (1.0) | 9.3 | 1.4 × 10⁵ | 2.9 × 10¹⁰ | 9.1 × 10²⁰ |
| Xavier: √(1 / inputs) | 0.58 | 0.14 | 0.026 | 0.00075 |
| He: √(2 / inputs) | 0.82 | 0.77 | 0.84 | 0.77 |

With small weights the signal has vanished by layer 10: every input produces the same output, zero, and there is nothing to learn from. With large weights it has exploded. Only one row is stable.

The reasoning: a layer with `n` inputs sums `n` terms, so its output variance is `n` times the weight variance times the input variance. To keep variance unchanged, the weight variance should be `1 / n`. That is **Xavier** (or Glorot) initialization, and it is right for `tanh`. ReLU zeroes half of its inputs, halving the variance, so it needs double: variance `2 / n`. That is **He** (or Kaiming) initialization.

The table shows what happens when the scheme does not match the activation: Xavier with ReLU loses a factor of about 800 over 20 layers.

Rule: **He for ReLU-family activations, Xavier for tanh and sigmoid.** PyTorch's layers default to a reasonable scheme, which is why small networks "just work". And never initialize all weights to the same value: identical units receive identical gradients and stay identical forever.

### Normalization

Good initialization fixes the scale at the start. As weights change during training, scales drift. **Normalization layers** re-standardize activations inside the network on every forward pass.

**Batch normalization** standardizes each *feature* across the *batch*: subtract the batch mean, divide by the batch standard deviation, then apply a learned scale and shift.

It behaves differently in training and evaluation. In training it uses the current batch's statistics and maintains running averages. In evaluation it uses the running averages. This is why `model.eval()` matters (lesson 4.6): without it, one example's prediction depends on what else happens to be in the batch.

**Layer normalization** standardizes each *example* across its own *features*. It needs no batch statistics, so it behaves identically in training and evaluation, works with a batch of one, and suits sequences of varying length.

| | Batch norm | Layer norm |
|---|---|---|
| Averages over | The batch, per feature | The features, per example |
| Depends on batch size | Yes | No |
| Train and eval differ | Yes | No |
| Used in | Convolutional networks | Transformers, language models |

Transformers use layer normalization, or its simplification **RMSNorm**, which skips the mean subtraction (exercise 1). Normalization also makes training far less sensitive to the learning rate and to initialization.

### Residual connections

Instead of having a layer compute a whole new representation, have it compute a **change** and add it to its input:

```
plain:      output = f(x)
residual:   output = x + f(x)
```

That `x +` is a **skip connection**. Its effect on the backward pass is the important part. The derivative of `x + f(x)` with respect to `x` is `1 + f'(x)`. The `1` means the gradient passes straight through the addition, unchanged, however small `f'` is. Stack a hundred such blocks and there is still a direct path from the loss to the first layer, along which nothing is multiplied.

The measurement, on a 30-block network: gradient norm at the first block compared with the last.

| Network | First block | Last block | Ratio |
|---|---|---|---|
| Plain | 1.9 × 10⁻⁸ | 5.4 × 10⁻² | 0.0000004 |
| Residual | 2.4 | 1.3 | 1.8 |
| Residual + layer norm | 2.2 | 0.63 | 3.5 |

In the plain network the first block's gradient is a few millionths of the last block's. It will not learn in any reasonable time. With skip connections every block receives a gradient of similar size.

The consequence for training, using a test described below: after 300 steps on a single batch of 64 examples,

| Network | Loss |
|---|---|
| Plain, 30 blocks | 1.52 |
| Residual + layer norm, 30 blocks | 0.0000 |

The starting loss is `ln 5 = 1.61`. The plain network could not even memorize 64 examples. The residual one fits them perfectly.

A second way to see it: a residual block that outputs zero leaves its input untouched. So a deep residual network starts out behaving like a shallow one and adds refinements as it learns, instead of having to learn the identity through thirty transformations.

In a transformer, the running sum that every block adds to is called the **residual stream**. Each attention layer and feed-forward layer reads from it and writes back to it.

### Putting it together

The modern "pre-norm" block:

```
x = x + sublayer(norm(x))
```

Normalize the input, apply the sublayer, add the result to the unnormalized input. Lesson 5.2 builds a transformer block that is exactly this, twice.

### Debugging a training run

Work through these in order. Each takes minutes and rules out a class of bugs.

**1. Check the first loss value.** An untrained classifier should predict roughly uniformly, giving a loss of `ln(number of classes)`: 2.30 for 10 classes, 10.8 for a 50,000-token vocabulary. A very different first value means a bug in the loss, the labels or the initialization.

**2. Overfit one batch.** Take a single small batch and train on it alone for a few hundred steps. A correct model, loss and loop will drive the loss to nearly zero. If they cannot, something is broken, and there is no point training on the full dataset. This is the single most useful debugging step in deep learning.

**3. Look at gradient norms per layer.** All zeros: a broken graph, a detached tensor, or dead units. Vanishing towards the input: depth without skip connections or normalization. Enormous: exploding gradients.

**4. Read the loss curves.**

| What you see | Likely cause |
|---|---|
| Loss flat from the start, at the chance value | Learning rate too low, a bug, or no gradient flow |
| Loss goes to `NaN` or jumps upward | Learning rate too high, exploding gradients |
| Loss falls, then plateaus high | Underfitting, or the learning rate needs decay |
| Training loss falls, validation loss rises | Overfitting (lesson 4.4) |
| Very noisy loss | Batch size too small or learning rate too high |
| Validation better than training | Dropout active in training only (normal), or a leak |

**5. Then tune.** Learning rate first, on a log scale. Everything else second.

**Gradient clipping** is the standard guard against the occasional huge gradient: if the gradient's overall norm exceeds a threshold, scale it down to that threshold (lesson 3.8). A threshold of 1.0 is common for transformers.

## Build it from scratch

[training_deep.py](training_deep.py), tested in [test_training_deep.py](test_training_deep.py). Run it to reproduce all three tables:

```bash
uv run --group dl python tracks/04-ml-and-deep-learning/lessons/07-training-deep-networks/training_deep.py
```

Layer normalization is three lines:

```python
mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
return (x - mean) / torch.sqrt(var + eps) * weight + bias
```

`dim=-1` means "across the features of each example". Batch normalization differs in two ways: it averages over `dim=0`, the batch, and it has a training branch and an evaluation branch. Both implementations are tested against PyTorch's own layers, and agree.

The residual block is one conditional:

```python
out = torch.tanh(self.linear(self.norm(x)))
return x + out if self.residual else out
```

`overfit_one_batch` is the debugging check as a function. The test `test_a_plain_deep_network_cannot_even_fit_one_batch` runs it on both architectures; `test_a_shallow_network_passes_the_one_batch_check` shows that the plain architecture is fine at two blocks. The failure is caused by depth, not by a bug, and the one-batch check is what reveals it.

## In production

- **Transformers**: pre-norm blocks with RMSNorm or LayerNorm, residual connections throughout, and GELU or SiLU activations.
- **Convolutional networks**: batch normalization and residual blocks; this is the ResNet architecture (lesson 4.8).
- `nn.init.kaiming_normal_` and `nn.init.xavier_uniform_` set initializations explicitly.
- `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` goes between `backward()` and `step()`.
- **Log everything**: loss, learning rate, and gradient norm per step, to a tracker such as Weights & Biases or MLflow (lesson 14.2). A gradient-norm chart catches instability before the loss shows it.
- **Learning-rate warm-up** (lesson 3.8) covers the unstable first steps.
- **Fine-tuning** starts from a trained model, so initialization matters only for the new parts: a classifier head, or LoRA matrices. LoRA initializes one of its two matrices to zero so the adapter starts as a no-op, the residual idea again.

## Pitfalls

- **Skipping the one-batch check** and debugging on the full dataset, where every experiment takes hours.
- **Ignoring the first loss value.**
- **Batch norm with tiny batches.** The statistics are too noisy. Use layer or group normalization.
- **Forgetting `model.eval()`** with batch norm or dropout.
- **A learning rate tuned for one batch size** reused at another.
- **Dead ReLUs.** A unit whose input is always negative outputs zero, receives zero gradient, and never recovers. Too high a learning rate causes it; leaky variants such as GELU avoid it.
- **Adding normalization and still using a bias** in the preceding linear layer. Harmless, but redundant.
- **Clipping so hard that learning stalls.** Log the pre-clip norm to see how often clipping fires.
- **Blaming the architecture** before checking the data. A surprising share of training bugs are data bugs: wrong labels, wrong normalization, misaligned inputs and targets.

## Exercises

See [exercises.md](exercises.md). Solutions: [training_deep_solutions.py](training_deep_solutions.py).

## Quiz

1. Why do gradients vanish or explode in deep networks?
2. Which initialization suits ReLU, and why does it differ from the one for tanh?
3. What does batch normalization average over, and layer normalization?
4. Why does a residual connection help gradients reach early layers?
5. What should the first loss be for a 100-class classifier?
6. What does failing to overfit a single batch tell you?

<details>
<summary>Answers</summary>

1. The signal and the gradient are products of many per-layer factors; factors consistently below 1 shrink them exponentially, above 1 grow them.
2. He, with variance `2 / n`. ReLU zeroes half its inputs, halving the variance, so the weights need twice the variance that Xavier's `1 / n` gives.
3. Batch norm: over the batch, for each feature. Layer norm: over the features, for each example.
4. The derivative of `x + f(x)` contains a 1, so the gradient passes through the addition unchanged, giving a direct path that involves no multiplication.
5. `ln 100 ≈ 4.6`.
6. There is a bug or a structural problem in the model, loss or training loop; it is not a data-quantity or generalization issue.

</details>

## Interview questions

1. **What are vanishing and exploding gradients, and how are they addressed?** Products of per-layer factors; initialization matched to the activation, normalization, residual connections, ReLU-family activations, gradient clipping.
2. **Batch norm versus layer norm.** What each averages over, the train/eval difference, batch-size dependence, and why transformers use layer norm.
3. **Why do residual connections work?** A gradient path with no multiplication; blocks learn corrections to the identity; a deep network starts as a shallow one.
4. **Your model's loss is not decreasing. Walk me through your debugging.** Initial loss value, overfit one batch, gradient norms, learning-rate sweep, data and label checks, then architecture.
5. **Explain He initialization.** Variance `2 / fan_in` keeps activation variance constant through ReLU layers; derive it from the variance of a sum and the halving by ReLU.
6. **What is in a transformer block, and why?** Pre-norm, attention, residual add; pre-norm, feed-forward, residual add. The norms control scale, and the residual stream carries gradient and information across depth.
