# 3.3 Derivatives and the chain rule

**Time:** about 3 hours. **Prerequisites:** 3.1.

**After this lesson you can:**

- Explain a derivative as a slope and a gradient as a direction
- Differentiate the functions that appear in neural networks
- Apply the chain rule to a composition of functions
- Check a hand-derived gradient numerically

## Why it matters

Training a model means adjusting millions of numbers so that an error measure goes down. The only practical way to know which way to adjust each one is the derivative. Every training run, every fine-tune and every LoRA adapter is this one idea, applied billions of times: compute how the loss changes with each parameter, then nudge each parameter the other way.

You will rarely differentiate by hand; frameworks do it automatically. But when a loss does not decrease, gradients explode, or a layer learns nothing, the diagnosis is in this lesson and the next.

## Concept

### The derivative is a slope

The derivative of `f` at `x` answers: if I increase `x` by a tiny amount, how much does `f(x)` change, per unit of change?

```
f'(x) ≈ (f(x + h) − f(x)) / h      for a very small h
```

For `f(x) = x²` at `x = 3`: `f(3) = 9`, `f(3.001) = 9.006001`, so the slope is about `0.006001 / 0.001 ≈ 6`. The exact answer is `2x = 6`.

Three readings of the sign and size, which is all training needs:

- **Positive** slope: increasing `x` increases `f`. To lower `f`, decrease `x`.
- **Negative** slope: the opposite.
- **Zero** slope: a flat spot, possibly a minimum.
- A **large** magnitude means `f` is sensitive to `x` here.

### Rules you need

| Function | Derivative |
|---|---|
| constant | 0 |
| `xⁿ` | `n xⁿ⁻¹` |
| `eˣ` | `eˣ` |
| `ln x` | `1 / x` |
| `c · f(x)` | `c · f'(x)` |
| `f(x) + g(x)` | `f'(x) + g'(x)` |
| `f(x) · g(x)` | `f'(x) g(x) + f(x) g'(x)` |

And the activation functions:

| Activation | Formula | Derivative | Note |
|---|---|---|---|
| Sigmoid | `1 / (1 + e⁻ˣ)` | `s(1 − s)` | At most 0.25; near 0 for large \|x\| |
| Tanh | `tanh(x)` | `1 − tanh²(x)` | At most 1; near 0 for large \|x\| |
| ReLU | `max(0, x)` | 1 if `x > 0`, else 0 | Does not shrink for positive inputs |

Those notes matter. A sigmoid's slope is tiny far from zero, so a gradient passing back through many sigmoids shrinks toward nothing: the **vanishing gradient** problem. ReLU's slope of exactly 1 for positive inputs is why it replaced sigmoid in deep networks.

### Partial derivatives and the gradient

A function of several variables has one derivative per variable, each computed by holding the others fixed. For `f(x, y) = x²y + 3y`:

```
∂f/∂x = 2xy          (treat y as a constant)
∂f/∂y = x² + 3       (treat x as a constant)
```

At `(2, 5)` these are 20 and 7. Collected into a vector, they form the **gradient**: `∇f = [20, 7]`.

The gradient has a geometric meaning that drives all of machine learning: **it points in the direction of steepest increase**, and its length is how steep. To decrease `f` fastest, step in the opposite direction. That is gradient descent (lesson 3.8).

When a function has several outputs as well as several inputs, the derivatives form a matrix, the **Jacobian**: entry `(i, j)` is how output `i` changes with input `j`. For a linear map `y = W x`, the Jacobian is `W` itself.

### The chain rule

Neural networks are compositions: the output of one function feeds the next. The chain rule says how to differentiate a composition: **multiply the slopes**.

```
if  y = f(u)  and  u = g(x),   then   dy/dx = dy/du · du/dx
```

If `u` changes 3 times as fast as `x`, and `y` changes 2 times as fast as `u`, then `y` changes 6 times as fast as `x`.

Example: `y = sin(x²)`. The outer function is `sin(u)` with slope `cos(u)`; the inner is `u = x²` with slope `2x`. So `dy/dx = cos(x²) · 2x`.

### Worked example: one neuron

A single neuron with a squared-error loss:

```
z = w·x + b          a = sigmoid(z)          loss = (a − y)²
```

With `w = 0.5`, `b = −0.2`, input `x = 2`, target `y = 1`.

Forward:

```
z = 0.5 · 2 − 0.2 = 0.8
a = sigmoid(0.8) = 0.690
loss = (0.690 − 1)² = 0.0961
```

Backward, one local slope at a time, starting from the loss:

```
dloss/da = 2(a − y)   = 2(0.690 − 1)       = −0.620
da/dz    = a(1 − a)   = 0.690 · 0.310      =  0.214
dz/dw    = x          =  2
dz/db    = 1
```

Multiply along the chain:

```
dloss/dw = −0.620 · 0.214 · 2 = −0.265
dloss/db = −0.620 · 0.214 · 1 = −0.133
```

Both are negative, so increasing `w` or `b` lowers the loss. That makes sense: the output 0.690 is below the target 1, and raising either pushes it up.

Notice that `dloss/da · da/dz` was computed once and reused for both parameters. Reusing shared pieces like this, on a much larger scale, is backpropagation (lesson 3.4).

### Gradient checking

Hand-derived gradients are easy to get wrong. The numerical derivative is slow but needs no derivation, so it makes a perfect test: compute both and compare. If the relative difference is below about 10⁻⁶, the derivation is right.

Use the **central difference**, `(f(x + h) − f(x − h)) / 2h`. Stepping both ways cancels most of the approximation error; the test shows it is over a thousand times more accurate than the one-sided version at the same `h`.

## Build it from scratch

[derivatives.py](derivatives.py), tested in [test_derivatives.py](test_derivatives.py).

The numerical gradient nudges one input at a time:

```python
def gradient(f, x, h=1e-5):
    grad = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        step = np.zeros_like(x, dtype=float)
        step.flat[i] = h
        grad.flat[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad
```

It costs two function evaluations per input. For a model with a billion parameters that is two billion forward passes for one gradient, which is why it is used only for checking.

`loss_and_gradient` is the worked example in code, and the test confirms its two derivatives against numerical ones.

`gradient_check` compares an analytic gradient with the numerical one. The test gives it the correct gradient of `Σx³`, which is `3x²`, and a wrong one, `2x²`, and it tells them apart decisively.

## In production

- **Automatic differentiation.** PyTorch records the operations of the forward pass and applies the chain rule backwards for you: `loss.backward()`. You write only the forward computation. Lesson 4.5 builds such an engine.
- `torch.autograd.gradcheck` is the library version of `gradient_check`. Use it whenever you write a custom operation.
- **Vanishing and exploding gradients** are the chain rule misbehaving: a product of many factors below 1 shrinks to nothing, and of many factors above 1 blows up. Residual connections, normalization layers and careful initialization (lesson 4.7) exist to keep that product near 1.
- **Gradient clipping** caps the gradient's length to survive the occasional explosion (lesson 3.8).

## Pitfalls

- **Too large or too small a step in numerical derivatives.** Too large and the approximation is poor; too small and floating-point rounding dominates. Around 10⁻⁵ works for functions of ordinary scale.
- **Forgetting the inner derivative.** The derivative of `sin(x²)` is not `cos(x²)`.
- **Evaluating the outer derivative at the wrong point.** It is taken at the inner function's *output*, not at `x`.
- **Checking at a kink.** ReLU has no derivative at exactly 0; a numerical check there gives a misleading value.
- **Sign confusion.** The gradient points uphill. Minimizing means stepping against it.
- **Assuming a zero gradient means a minimum.** It can be a maximum or a saddle point.

## Exercises

See [exercises.md](exercises.md). Solutions: [derivatives_solutions.py](derivatives_solutions.py).

## Quiz

1. What does a derivative of −3 at a point tell you?
2. What is the gradient of `f(x, y) = x²y + 3y` at `(1, 2)`?
3. Which way does the gradient point, and which way do you step to minimize?
4. State the chain rule in words.
5. Why is the sigmoid's derivative a problem in deep networks?
6. Why is the numerical gradient used for checking but not for training?

<details>
<summary>Answers</summary>

1. Increasing the input slightly decreases the output at a rate of 3 per unit.
2. `[2xy, x² + 3] = [4, 4]`.
3. Toward steepest increase; step in the opposite direction.
4. The derivative of a composition is the product of the derivatives of its parts, each taken at the value it actually receives.
5. It is at most 0.25 and nearly zero for large inputs, so a gradient multiplied through many of them vanishes.
6. It needs two evaluations of the whole function per parameter, which is far too slow for millions of parameters.

</details>

## Interview questions

1. **What is a gradient and why does training use it?** The vector of partial derivatives of the loss with respect to the parameters; it gives the direction of steepest increase, so stepping against it reduces the loss.
2. **Explain the chain rule and its role in neural networks.** A network is a composition of functions; the chain rule multiplies local derivatives to get the effect of an early parameter on the final loss.
3. **What are vanishing and exploding gradients, and what mitigates them?** Products of many factors far from 1; ReLU-family activations, residual connections, normalization, initialization, clipping.
4. **How would you verify a hand-written backward pass?** Compare with central-difference numerical gradients on a small input, using relative error and double precision.
5. **Why ReLU instead of sigmoid in hidden layers?** A gradient of 1 for positive inputs avoids shrinkage, and it is cheap; mention dead units as its weakness.
