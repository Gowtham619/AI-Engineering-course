# Exercises: 4.4 Bias, variance and regularization

Solutions are in [bias_variance_solutions.py](bias_variance_solutions.py).

## 1. Diagnose

For each case, name the problem and one thing to try. The target error is 5% in each.

| Case | Training error | Validation error |
|---|---|---|
| A | 1% | 18% |
| B | 21% | 23% |
| C | 4% | 6% |
| D | 0.1% | 5% |
| E | 12% | 30% |

Then write `diagnose(train_error, val_error, target_error)` returning `"underfitting"`, `"overfitting"` or `"good fit"`.

<details>
<summary>Answers</summary>

A: overfitting; regularize or add data. B: underfitting; a more flexible model. C: a good fit. D: the gap is proportionally large, but validation error meets the target, so there is no problem to solve; a low training error is not itself a fault. E: both. Training error is above target *and* the gap is large; fix the underfitting first, since regularizing now would raise the training error further.

</details>

## 2. Choose the penalty by cross-validation

Write `select_l2(x, y, degree, candidates, k)` that returns the penalty with the lowest k-fold cross-validated error (lesson 4.1). Run it for a degree-12 polynomial on 40 points with candidates from 0 to 1,000. Why cross-validation instead of a single validation split here?

<details>
<summary>Answer</summary>

With 40 points, a single validation split would have perhaps 8 points, and the error measured on 8 points is very noisy, so the chosen penalty would depend heavily on which points happened to be held out. Cross-validation uses every point for validation once and averages.

</details>

## 3. L1 and sparsity

An L1 penalty, `λ × Σ|w|`, pushes weights to *exactly* zero, unlike L2. Its effect on a weight is the **soft-threshold**: shrink towards zero by a fixed amount, and set to zero anything that would cross. Write `soft_threshold(w, amount)`. Apply it to `[3.0, −0.2, 0.05, −2.0]` with amount 0.5. What use is a model with many weights exactly zero?

## 4. Why ensembles work

If `n` models each have error variance `σ²` and their errors have pairwise correlation `ρ`, the variance of their average is

```
ρ σ² + (1 − ρ) σ² / n
```

Write `ensemble_variance(single_variance, n_models, correlation)`. Compute it for 100 models at correlations 0, 0.3 and 1. What does the result say about how to build a good ensemble, and why does a random forest randomize its trees?

<details>
<summary>Answer</summary>

At correlation 0 the variance falls to 1% of a single model's. At 0.3 it cannot fall below 30%, however many models are added. At 1 averaging does nothing. The benefit depends on the models making *different* errors, which is why a random forest deliberately decorrelates its trees with bootstrap samples and random feature subsets.

</details>

## 5. Augmentation

Write `augment_with_noise(x, y, copies, scale)` that adds jittered copies of each input with the same label. Fit a degree-12 polynomial to 30 points with and without 20 jittered copies, and compare validation error over many datasets. Why does this help, and when would it hurt?

<details>
<summary>Answer</summary>

Jittering tells the model that points near a training input should have nearly the same output, which discourages wild swings between training points; it acts like a smoothness penalty. It hurts when the jitter is large enough to change the correct label, for instance if the true function changes quickly, or in images if a transformation turns one class into another.

</details>

## 6. Early stopping in practice

Fit the degree-12 polynomial by gradient descent on the mean squared error instead of the closed form, recording validation error at every step. Plot training and validation error against steps. Use the lesson's `early_stopping_step` to choose where to stop. How does the stopped model compare with the fully trained one and with the L2-penalized one?

## 7. Stretch: see the curves

For degrees 1, 3 and 12, fit 20 different datasets each and plot all 20 fitted curves on one chart per degree, with the true sine curve on top. Bias is the distance from the *centre* of the bundle to the truth; variance is the *width* of the bundle. Describe each chart in one sentence.
