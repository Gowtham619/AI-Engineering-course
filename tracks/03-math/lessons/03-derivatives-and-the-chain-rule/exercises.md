# Exercises: 3.3 Derivatives and the chain rule

Solutions are in [derivatives_solutions.py](derivatives_solutions.py). Verify every hand derivation with the lesson's `derivative`, `gradient` or `gradient_check`.

## 1. By hand

Differentiate on paper, then check numerically at `x = 1.5`.

1. `f(x) = 3x⁴ − 2x + 7`
2. `f(x) = (2x + 1)³`
3. `f(x) = e^(−x²)`
4. `f(x) = ln(1 + eˣ)` (this function is called softplus; what familiar function is its derivative?)
5. `f(x, y) = x·y² + sin(x)`: both partial derivatives.

<details>
<summary>Answers</summary>

1. `12x³ − 2`.
2. `3(2x + 1)² · 2 = 6(2x + 1)²`.
3. `−2x · e^(−x²)`.
4. `eˣ / (1 + eˣ)`, which is the sigmoid.
5. `∂f/∂x = y² + cos(x)`, `∂f/∂y = 2xy`.

</details>

## 2. Gradient of mean squared error

Write `mse_gradient(predictions, targets)`: the gradient of `mean((p − t)²)` with respect to the predictions. Check it with `gradient_check`. Where does the `1 / n` come from?

## 3. The softmax Jacobian

Softmax has several inputs and several outputs, so its derivative is a matrix. Derive and write `softmax_jacobian(z)`:

```
∂sᵢ/∂zⱼ = sᵢ(1 − sᵢ)   if i = j
        = −sᵢ sⱼ        otherwise
```

Check it against the lesson's numerical `jacobian`. Then explain two properties you can read off it: why each column sums to zero, and why the diagonal is positive while everything else is negative.

<details>
<summary>Answer</summary>

The outputs always sum to 1, so any change in one logit must leave the total unchanged: the changes sum to zero. Raising a logit raises its own probability (positive diagonal) and, since the total is fixed, takes probability away from every other class (negative off-diagonal).

</details>

## 4. Linear regression

For predictions `x @ w` and loss `mean((x @ w − y)²)`, derive the gradient with respect to `w` and write `linear_regression_gradient(w, x, y)`. Confirm it is zero at the true weights. Use the shapes to guide you: the gradient must have the same shape as `w`.

## 5. Directional derivative

The slope of a function when moving in an arbitrary direction is the gradient dotted with the unit vector in that direction. Write `directional_derivative(grad, direction)`. For `f(x, y) = x² + y²` at `(3, 4)`, compute the slope along the gradient, against it, and at right angles to it. What do the three numbers show?

<details>
<summary>Answer</summary>

Along the gradient the slope is 10, the gradient's length and the largest possible. Against it, −10, the steepest descent. At right angles, 0: you are moving along a contour line, where the function does not change. This is the proof in miniature that the gradient is the direction of steepest ascent.

</details>

## 6. Stretch: watch gradients vanish

Compose `n` sigmoids: `f(x) = sigmoid(sigmoid(...sigmoid(x)))`. Compute the derivative at `x = 0.5` for `n` = 1, 5, 10, 20 using the chain rule (a running product of local slopes). Repeat with ReLU. Plot both on a log scale.
