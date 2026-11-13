# 3.8 Optimization

**Time:** about 3.5 hours. **Prerequisites:** 3.3, 3.4.

**After this lesson you can:**

- Implement gradient descent, momentum and Adam from their update rules
- Predict what a learning rate that is too small or too large will do
- Explain why Adam is the default optimizer for transformers
- Describe mini-batches, learning-rate schedules, weight decay and gradient clipping

## Why it matters

Backpropagation tells you which direction lowers the loss. Optimization decides how far to move and how to use the history of past gradients. Every training run and fine-tune comes with settings that originate here: learning rate, optimizer, warm-up steps, weight decay, batch size. When a fine-tune diverges, plateaus or forgets what the model knew, the cause is usually one of these numbers.

## Concept

### Gradient descent

The gradient points uphill, so step the other way:

```
x ← x − learning_rate × gradient
```

Repeat until the loss stops improving. Everything else in this lesson is a refinement of that line.

### The learning rate

The single most important hyperparameter. Minimizing `f(x) = x²` from `x = 10`, where the gradient is `2x`:

| Learning rate | Update | After 3 steps | Behaviour |
|---|---|---|---|
| 0.01 | `x ← 0.98x` | 9.41 | Converges, very slowly |
| 0.4 | `x ← 0.2x` | 0.08 | Converges quickly |
| 0.9 | `x ← −0.8x` | −5.12 | Overshoots back and forth, still converges |
| 1.1 | `x ← −1.2x` | −17.28 | Each step lands further away: diverges |

Too small wastes compute. Too large blows up. The useful range is narrow, and it depends on the **curvature**: how sharply the loss bends. A steep valley tolerates only small steps.

### The real difficulty: different curvature in different directions

Consider a stretched bowl, `f(x, y) = ½(x² + 25y²)`. It is 25 times steeper in `y` than in `x`.

- The steep direction limits the learning rate: above `2 / 25 = 0.08`, the `y` coordinate overshoots further each step and diverges.
- But a learning rate small enough for `y` makes progress along the gentle `x` direction painfully slow.

One learning rate has to serve both, and it is the wrong size for at least one of them. Gradient descent zigzags across the steep walls of the valley while crawling along its floor. Real loss surfaces have millions of directions with curvatures spanning many orders of magnitude. This mismatch, not the mere existence of a minimum, is what makes optimization hard, and it is what the next two methods address.

### Momentum

Keep a running **velocity**: a decaying sum of past gradients, and step along that.

```
velocity ← β × velocity + gradient
x ← x − learning_rate × velocity
```

With `β = 0.9`, the picture is a heavy ball rolling downhill.

- Along the valley floor, gradients keep pointing the same way, so velocity builds up and progress accelerates. With a constant gradient the steps grow: 0.1, 0.19, 0.271, approaching ten times the plain step.
- Across the steep walls, gradients alternate in sign and largely cancel, which damps the zigzag.

### Adam

Adam combines momentum with a **separate step size for every parameter**. It tracks two running averages:

```
m ← β₁ m + (1 − β₁) × gradient          the average gradient: direction
v ← β₂ v + (1 − β₂) × gradient²         the average squared gradient: typical size
x ← x − learning_rate × m̂ / (√v̂ + ε)
```

The hats denote a bias correction, explained below. The key step is the division by `√v`. A parameter whose gradients are consistently large gets a large `v` and is scaled down. One whose gradients are tiny is scaled up. The result is that **each parameter moves by roughly the learning rate per step, regardless of the scale of its gradient**.

That directly fixes the stretched-bowl problem. The steep `y` direction has large gradients and is slowed; the gentle `x` direction has small gradients and is sped up.

Concretely, a first Adam step with learning rate 0.1 on gradients of 0.001 and 1,000 moves both parameters by 0.1. Plain gradient descent would move them by 0.0001 and 100, a factor of a million apart.

**Bias correction.** `m` and `v` start at zero, so for the first steps they underestimate the true averages. Dividing by `1 − βᵗ` corrects this, and the correction fades as `t` grows.

Defaults that almost always work: `β₁ = 0.9`, `β₂ = 0.999`, `ε = 10⁻⁸`. The learning rate still needs tuning.

### Stochastic gradient descent and mini-batches

The true gradient is an average over the entire dataset, far too expensive to compute for every step. Instead, estimate it from a small random **mini-batch** of examples. The estimate is noisy but cheap, so you take many more steps for the same compute.

- An **epoch** is one pass through the dataset.
- **Batch size** trades noise against cost. Larger batches give smoother gradients and use more memory.
- The noise is not purely a nuisance: it helps the optimizer escape sharp minima that generalize poorly.

### Learning-rate schedules

The best learning rate changes during training. The standard schedule for transformers:

1. **Warm-up**: rise linearly from near zero to the peak over the first few hundred or thousand steps. Early gradients are large and erratic, and Adam's running averages are not yet reliable; a full-size step at the start can wreck the weights.
2. **Decay**: fall gradually, usually along a cosine curve, so the model settles into a minimum instead of bouncing around it.

### Two more tools

**Weight decay** shrinks every weight slightly at each step, which discourages large weights and reduces overfitting. **AdamW** applies the decay directly to the weights instead of through the gradient, where Adam's rescaling would distort it. AdamW is the standard optimizer for transformers.

**Gradient clipping** rescales the gradient when its length exceeds a threshold. An occasional enormous gradient would otherwise throw the weights far away in a single step.

## Build it from scratch

[optimizers.py](optimizers.py), tested in [test_optimizers.py](test_optimizers.py). Each optimizer is a small class with one method, `step(x, grad)`.

```python
class Adam:
    def step(self, x, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return x - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
```

Run the comparison on the stretched bowl:

```bash
uv run python tracks/03-math/lessons/08-optimization/optimizers.py
```

```
stretched bowl, 100 steps from (10, 1); the minimum is 0 at (0, 0)
  gradient descent lr=0.07:  f = 2.49e-05
  gradient descent lr=0.09:  f = 3.01e+20
  momentum         lr=0.02:  f = 9.98e-04
  adam             lr=0.5 :  f = 1.12e-03
```

The first two lines are the lesson in miniature. A learning rate of 0.07 works well. At 0.09, just past the `2 / 25 = 0.08` limit, the loss reaches 10²⁰. The test pins the boundary down precisely: 0.079 converges and 0.081 diverges.

The harder test function is Rosenbrock's: a curved, narrow valley with its minimum at `(1, 1)`. After 2,000 steps from `(−1, 1)`:

| Optimizer | Final value of the function |
|---|---|
| Gradient descent | 0.074 |
| Momentum | 0.00005 |
| Adam | 4 × 10⁻¹⁶ |

Plain descent finds the valley quickly and then crawls along its floor. Momentum builds speed along it. Adam adapts to the very different scales of the two coordinates. Project P04 plots these paths.

One caveat shows up if you keep going: with a constant learning rate, Adam after 20,000 steps sits at about 6 × 10⁻⁴, *worse* than at 2,000. Its steps are always roughly the size of the learning rate, so near a minimum it keeps hopping around instead of settling. That is exactly why learning-rate decay is used with it.

## In production

- `torch.optim.AdamW` is the default for transformers. Plain SGD with momentum remains common for convolutional vision models.
- **Fine-tuning needs much smaller learning rates than training from scratch**: typically 10⁻⁵ to 5 × 10⁻⁵ for full fine-tuning and around 10⁻⁴ for LoRA adapters. Too high and the model forgets what it knew, known as catastrophic forgetting.
- Typical starting values: warm-up over the first 3-10% of steps, cosine decay, weight decay 0.01 to 0.1, gradient clipping at a norm of 1.0.
- If memory limits the batch size, **gradient accumulation** sums gradients over several small batches before stepping.
- Read the loss curve: flat from the start means the learning rate is too low or something is broken; `NaN` or a sudden jump means it is too high or gradients exploded; training loss falling while validation loss rises means overfitting.

## Pitfalls

- **Not tuning the learning rate.** It matters more than the choice of optimizer.
- **No warm-up with Adam on a transformer.** Early large steps can damage training permanently.
- **A constant learning rate to the end.** The model keeps bouncing around the minimum.
- **Using a from-scratch learning rate for fine-tuning.**
- **Forgetting to zero gradients** between steps in PyTorch, so they accumulate unintentionally.
- **Weight decay on biases and normalization parameters.** Usually excluded.
- **Changing the batch size without adjusting the learning rate.** Larger batches generally support larger learning rates.
- **Judging by training loss alone.** Optimization success is not generalization; watch a validation set.

## Exercises

See [exercises.md](exercises.md). Solutions: [optimizers_solutions.py](optimizers_solutions.py).

## Quiz

1. Write the gradient descent update.
2. What happens when the learning rate is too large?
3. Why does one learning rate work badly when curvature differs between directions?
4. What does momentum's velocity accumulate, and what two effects does that have?
5. What does dividing by `√v` do in Adam?
6. Why warm up the learning rate?

<details>
<summary>Answers</summary>

1. `x ← x − learning_rate × gradient`.
2. Steps overshoot the minimum by more each time and the loss diverges.
3. It must be small enough for the steepest direction, which makes it far too small for the gentle ones.
4. A decaying sum of past gradients; consistent directions speed up, alternating ones cancel.
5. Normalizes each parameter's step by the typical size of its gradient, so every parameter moves at a similar rate.
6. Early gradients are large and Adam's statistics are unreliable; small initial steps avoid damaging the weights.

</details>

## Interview questions

1. **Explain Adam.** Running averages of the gradient and squared gradient, bias correction, per-parameter step sizes; why it suits transformers; AdamW's decoupled weight decay.
2. **SGD versus Adam: when would you choose each?** Adam converges quickly with little tuning and handles badly scaled problems; SGD with momentum can generalize slightly better on some vision tasks at the cost of more tuning.
3. **How do you choose a learning rate?** Start from known values for the model type, run a short sweep on a log scale, watch the loss curve; lower for fine-tuning.
4. **Why warm-up and decay?** Unstable early statistics and large early gradients; settling near a minimum later.
5. **Your training loss goes to `NaN`. What do you check?** Learning rate too high, missing gradient clipping, numerical issues such as `log(0)` or division by zero, bad data, mixed-precision overflow.
6. **What is catastrophic forgetting and how do you limit it?** Fine-tuning overwrites prior knowledge; use a low learning rate, few steps, parameter-efficient methods such as LoRA, and mix in general data.
