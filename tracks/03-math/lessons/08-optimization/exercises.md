# Exercises: 3.8 Optimization

Solutions are in [optimizers_solutions.py](optimizers_solutions.py). Reuse `minimize`, `bowl_gradient` and `rosenbrock_gradient` from the lesson.

## 0. By hand

Minimize `f(x) = x²` from `x = 10`. The gradient is `2x`.

1. Three steps of gradient descent with learning rate 0.4.
2. Three steps with learning rate 1.1. What is happening?
3. For which learning rates does this converge at all? Derive it from the update `x ← (1 − 2·lr)·x`.

<details>
<summary>Answers</summary>

1. Each step multiplies `x` by `1 − 0.8 = 0.2`: 2, 0.4, 0.08.
2. Each step multiplies by `1 − 2.2 = −1.2`: −12, 14.4, −17.28. It overshoots the minimum and lands further away each time.
3. It converges when `|1 − 2·lr| < 1`, that is for learning rates between 0 and 1. In general the limit is 2 divided by the curvature, which is 2 here.

</details>

## 1. RMSProp

Implement `RMSProp`: keep a running average `v` of the squared gradient and step by `learning_rate × gradient / (√v + ε)`. It is Adam without momentum and without bias correction. Show that its first step is the same size for gradients of 0.001 and 1,000.

## 2. AdamW

Subclass the lesson's `Adam` to make `AdamW`: after the Adam step, also subtract `learning_rate × weight_decay × x`. Demonstrate the difference from plain Adam using a parameter that receives a zero gradient. Why is the decay applied outside the adaptive update?

<details>
<summary>Answer</summary>

If the decay were added to the gradient, Adam would divide it by `√v` like everything else, so parameters with large gradients would be decayed less than parameters with small ones. Applying it directly shrinks every weight by the same proportion.

</details>

## 3. Gradient clipping

Write `clip_by_norm(grad, max_norm)`: if the gradient's length exceeds `max_norm`, scale it down to exactly that length, keeping its direction. Why clip the norm of the whole gradient instead of clipping each component separately?

<details>
<summary>Answer</summary>

Clipping components independently changes the gradient's direction, so the step no longer points downhill as steeply. Scaling the whole vector preserves the direction and limits only the step size.

</details>

## 4. Mini-batch SGD

Write `sgd_linear_regression(x, y, learning_rate, epochs, batch_size)` that fits least-squares weights with mini-batch stochastic gradient descent, shuffling each epoch. Use lesson 3.3's regression gradient. Run it with batch sizes 1, 16 and the full dataset, and plot the loss per step. How do the curves differ?

<details>
<summary>Answer</summary>

Batch size 1 gives a jagged curve that descends quickly per example processed but never settles. The full batch gives a smooth curve with one expensive step per epoch. A moderate batch is the practical middle: mostly smooth, and many updates per epoch.

</details>

## 5. Find the boundary

On the lesson's stretched bowl, find by experiment the largest learning rate for which plain gradient descent converges, to two decimal places. Then change the bowl's steepness from 25 to 100 and repeat. State the rule.

<details>
<summary>Answer</summary>

Just under 0.08 with steepness 25 and just under 0.02 with steepness 100: the limit is 2 divided by the largest curvature. A steeper direction forces a smaller learning rate for everything.

</details>

## 6. Schedule a run

Using `warmup_cosine`, compute the learning rate for every step of a 1,000-step run with a peak of `3e-4` and 50 warm-up steps, and plot it. Then rerun the Rosenbrock experiment with Adam for 20,000 steps using a cosine decay to zero instead of a constant rate. Does it settle closer to the minimum than the constant-rate run did?

## 7. Stretch: a learning-rate sweep

For gradient descent, momentum and Adam, sweep the learning rate across powers of ten from 10⁻⁴ to 1 on the Rosenbrock function for 2,000 steps, and plot the final value against the learning rate on log axes. Which optimizer works over the widest range of learning rates? What does that mean for how much tuning each needs?
