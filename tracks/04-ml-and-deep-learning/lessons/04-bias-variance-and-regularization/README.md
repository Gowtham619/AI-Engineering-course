# 4.4 Bias, variance and regularization

**Time:** about 3 hours. **Prerequisites:** 4.1, 4.2.

**After this lesson you can:**

- Tell underfitting from overfitting by comparing training and validation error
- Explain the bias-variance trade-off and what each term means
- Apply the main regularization tools: weight penalties, early stopping, dropout, more data
- Decide what to try next when a model is not good enough

## Why it matters

When a model disappoints, there are two opposite ways it can be wrong, and the remedies for one make the other worse. Adding capacity to a model that is already memorizing the training set, or collecting more data for a model too simple to use it, wastes weeks. The diagnosis in this lesson takes two numbers and tells you which direction to move.

It applies directly to fine-tuning. A LoRA adapter trained for too many epochs on a small dataset reproduces its training examples and loses general ability: overfitting. The controls are the ones in this lesson.

## Concept

### Two ways to fail

**Underfitting.** The model is too simple to capture the pattern. It does badly on the training data and equally badly on new data.

**Overfitting.** The model is flexible enough to fit the noise in the training data as if it were signal. It does very well on the training data and badly on new data.

### An experiment

Thirty training points drawn from a sine curve, with random noise added to each. Fit polynomials of increasing degree. A degree-1 polynomial is a straight line; higher degrees can bend more.

The noise has variance 0.09, so no model can have a validation error below 0.09. That is the **noise floor**, also called irreducible error.

| Degree | Training error | Validation error | Verdict |
|---|---|---|---|
| 1 | 0.265 | 0.302 | Underfitting: a line cannot follow a sine curve |
| 3 | 0.079 | 0.107 | Good: close to the 0.09 floor |
| 5 | 0.070 | 0.111 | Still good |
| 9 | 0.059 | 0.165 | Overfitting has begun |
| 12 | 0.050 | 0.753 | Severe overfitting |

Two things to see:

1. **Training error only goes down** as the model gets more flexible. It tells you nothing about whether the model is good. A degree-29 polynomial through 30 points would have a training error of zero.
2. **Validation error is U-shaped.** It falls while added flexibility captures real structure, then rises as flexibility starts fitting noise.

### The diagnosis

Compare the two errors with each other and with the error you need:

| Training error | Validation error | Diagnosis | What to do |
|---|---|---|---|
| High | High, about the same | **Underfitting** (high bias) | Bigger model, better features, train longer, less regularization |
| Low | Much higher | **Overfitting** (high variance) | More data, regularization, smaller model, stop earlier |
| Low | Low | Good fit | Ship it, or check the test set |

The **gap** between the two is the signal. At degree 1 the gap is 0.04 and both are bad. At degree 12 the gap is 0.70.

### Bias and variance

Imagine training the same kind of model on many different datasets drawn from the same source. You would get a different fitted curve each time.

- **Bias** is how far the *average* of those curves is from the truth. It is the error built into the model family: a straight line is wrong about a sine curve on average, however many datasets you average over.
- **Variance** is how much the curves differ from one another. A flexible model follows each dataset's noise, so its curve changes a lot when the data changes.

Expected error splits exactly into three parts:

```
expected error = bias² + variance + noise
```

Measured by actually training on 300 datasets:

| Degree | Bias² | Variance | Sum with noise (0.09) |
|---|---|---|---|
| 1 | 0.200 | 0.023 | 0.313 |
| 3 | 0.005 | 0.018 | 0.113 |
| 5 | 0.000 | 0.046 | 0.136 |
| 9 | 0.008 | 11.66 | 11.76 |

Degree 1 is almost all bias. Degree 9 has almost no bias and enormous variance: on some datasets the fitted curve swings wildly between the training points. Degree 3 balances the two.

(The variance at degree 9 is far larger than the *typical* validation error of 0.165 in the first table. The first table reports the median over datasets; the mean is dominated by a few datasets where the fit goes badly wrong. A high-variance model is fine most of the time and terrible occasionally, which is its own argument against it.)

**The trade-off**: making a model more flexible lowers bias and raises variance. The aim is the complexity that minimizes their sum.

### Regularization

Regularization is anything that reduces variance, usually at the cost of a little bias. The main tools:

**1. More data.** The most reliable cure for overfitting. With a degree-9 polynomial:

| Training points | Training error | Validation error |
|---|---|---|
| 15 | 0.025 | 3.966 |
| 30 | 0.061 | 0.145 |
| 100 | 0.082 | 0.101 |
| 1,000 | 0.088 | 0.091 |

With enough data, the flexible model reaches the noise floor, because noise averages out and cannot be memorized. More data does **not** fix underfitting: the straight line stays near 0.28 with 1,000 points. Before paying to collect data, check which problem you have.

**2. Weight penalties (L2, weight decay).** Add `λ × Σw²` to the loss. Large weights are what let a polynomial swing wildly, so penalizing them forces a smoother fit. At degree 12:

| Penalty λ | Training error | Validation error | Bias² | Variance |
|---|---|---|---|---|
| 0 | 0.050 | 0.753 | (unstable) | 89,560 |
| 0.01 | 0.068 | 0.115 | 0.002 | 0.062 |
| 1 | 0.146 | 0.182 | 0.078 | 0.024 |
| 10 | 0.330 | 0.370 | 0.268 | 0.019 |

A small penalty turns the worst model in the first table into one of the best: validation error falls from 0.753 to 0.115. As λ grows, variance keeps falling and bias rises, until at λ = 10 the model underfits. **The penalty strength is itself a dial between overfitting and underfitting**, and it is chosen on the validation set.

This is the practical conclusion most worth remembering: a flexible model with regularization usually beats a small model without it. That is how modern deep learning works: very large networks, heavily regularized.

**3. Early stopping.** When training iteratively, validation error falls, bottoms out, and then rises as the model starts to memorize. Stop at the bottom. Monitor validation loss, keep the best checkpoint, and stop when it has not improved for a set number of steps, the **patience**.

**4. Dropout.** During training, randomly set a fraction of a layer's activations to zero on every step. The network cannot rely on any single unit and must spread information across many. At inference, nothing is dropped. The standard "inverted" form scales the surviving activations up by `1 / (1 − rate)` during training so the expected value is unchanged and inference needs no adjustment.

**5. Data augmentation.** Create extra training examples by transforming existing ones in ways that preserve the label: flipping or cropping images, adding slight noise, paraphrasing text.

**6. Ensembling.** Average several models. Lesson 4.3's random forest is this idea: averaging cuts variance, most effectively when the models' errors are uncorrelated.

**7. A smaller model.** Fewer parameters, a lower LoRA rank, shallower trees.

### A modern caveat

Very large neural networks, with far more parameters than training examples, often generalize well despite fitting their training data perfectly, and their validation error can fall again as they get even bigger. The classical U-curve is not the whole story for them. The diagnosis in this lesson still holds in practice: compare training and validation error, and act on the gap.

## Build it from scratch

[bias_variance.py](bias_variance.py), tested in [test_bias_variance.py](test_bias_variance.py). Run it to reproduce every table above:

```bash
uv run python tracks/04-ml-and-deep-learning/lessons/04-bias-variance-and-regularization/bias_variance.py
```

Bias and variance are measured by brute force, exactly as defined:

```python
curves = np.array([predict(fit(*make_data(n_train, rng), degree, l2), grid)
                   for _ in range(n_datasets)])
bias_squared = np.mean((curves.mean(axis=0) - true_function(grid)) ** 2)   # average curve vs truth
variance = np.mean(curves.var(axis=0))                                    # spread between curves
```

This is only possible with synthetic data, where you know the true function and can draw as many datasets as you like. That is why experiments like this are run on toy problems: they let you see quantities that are invisible on real data.

The penalized fit adds `λ` to the diagonal of the normal equations, leaving the constant term free:

```python
penalty = l2 * np.eye(degree + 1)
penalty[0, 0] = 0.0
return np.linalg.solve(design.T @ design + penalty, design.T @ y)
```

Inverted dropout is three lines:

```python
keep = rng.random(x.shape) >= rate
return x * keep / (1 - rate)
```

One test verifies the decomposition numerically: for degree 3, the average validation error over 300 datasets equals bias² plus variance plus noise, to within 0.015.

## In production

- **Plot both curves.** Training and validation loss against training steps is the single most informative chart in machine learning. Lesson 4.7 is about reading it.
- **Fine-tuning** overfits quickly on small datasets. Use few epochs, a low learning rate, a small LoRA rank, and evaluate on held-out examples after every epoch.
- **Weight decay** is set in the optimizer (`AdamW(weight_decay=0.01)`), **dropout** as a layer (`nn.Dropout(0.1)`). Call `model.eval()` at inference so dropout switches off; forgetting to is a classic bug.
- **Early stopping** is built into most training frameworks. Always save the best checkpoint, not the last.
- **Prompts overfit too.** A prompt tuned heavily against a small set of examples can exploit their quirks. Hold examples out.
- Human-level or baseline performance gives a rough estimate of the noise floor: you cannot expect to beat the error inherent in the labels.

## Pitfalls

- **Judging a model by training error.**
- **Adding capacity to an overfitting model**, or data to an underfitting one.
- **Tuning the regularization strength on the test set.**
- **Leaving dropout on at inference**, or scaling it twice.
- **Stopping on training loss.** It always improves.
- **Too little patience.** Validation loss is noisy; stopping at the first uptick is premature.
- **Regularizing the bias term**, or normalization parameters.
- **Concluding from one random split.** The first table needed 200 datasets to be stable; a single split can mislead (lesson 3.9).
- **Chasing the noise floor.** If labels are noisy, no model fixes that; improve the labels.

## Exercises

See [exercises.md](exercises.md). Solutions: [bias_variance_solutions.py](bias_variance_solutions.py).

## Quiz

1. Training error 2%, validation error 25%. What is the problem and what would you try?
2. Training error 22%, validation error 24%, and you need 5%. What is the problem and what would you try?
3. Define bias and variance in one sentence each.
4. What happens to bias and variance as the L2 penalty increases?
5. Which problem does more data fix?
6. Why does inverted dropout scale the surviving activations?

<details>
<summary>Answers</summary>

1. Overfitting. More data, regularization (weight decay, dropout), early stopping, or a smaller model.
2. Underfitting. A more flexible model, better features, longer training, or less regularization.
3. Bias is the error of the average model across many training sets; variance is how much the model changes between training sets.
4. Variance falls and bias rises.
5. Overfitting. It does not help a model that is too simple.
6. To keep the expected activation the same as without dropout, so inference needs no change.

</details>

## Interview questions

1. **Explain the bias-variance trade-off.** Error decomposes into bias², variance and irreducible noise; flexibility lowers bias and raises variance; the goal is the minimum of their sum, and regularization moves along the trade-off.
2. **How do you tell whether a model is overfitting, and what do you do?** A large gap between training and validation error; then more data, regularization, early stopping, augmentation, ensembling, or a simpler model.
3. **What does L2 regularization do, and how does it differ from L1?** Penalizes squared weights, shrinking all of them smoothly; L1 penalizes absolute values and drives some weights to exactly zero, giving sparsity.
4. **How does dropout work, and why does it help?** Random zeroing of activations during training, with rescaling; prevents co-adaptation and acts like averaging many thinned networks; disabled at inference.
5. **Your fine-tuned model performs well on its training examples and poorly in production. What happened and what do you change?** Overfitting or a distribution mismatch; fewer epochs, lower rank or learning rate, more and more varied data, and a held-out evaluation that resembles production.
6. **Should you collect more data or build a bigger model?** Look at the learning curves: a gap that is still closing with data favours more data; training error stuck above the target favours a bigger model.
