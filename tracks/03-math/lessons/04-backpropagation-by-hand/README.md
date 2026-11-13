# 3.4 Backpropagation by hand

**Time:** about 4 hours. **Prerequisites:** 3.1, 3.3.

**After this lesson you can:**

- Draw a computation as a graph and pass gradients backward through it
- Derive the backward pass of a two-layer network, matrix shapes included
- Explain why softmax with cross-entropy has the gradient "probabilities minus target"
- Train a network with gradients you wrote yourself, and verify them numerically

## Why it matters

Backpropagation is the algorithm that trains every neural network, from a ten-parameter toy to the largest language model. It is the chain rule, organised so that the gradient with respect to every parameter is computed in a single backward sweep, at about the same cost as the forward pass.

You will never write it by hand in production. Doing it once, with every shape checked, is what turns `loss.backward()` from an incantation into something you can reason about. It is also a classic interview exercise.

## Concept

### Computation graphs

Any calculation can be drawn as a graph of simple operations. Take `L = (a·b + c)²`:

```
a ──┐
    (×)── d ──┐
b ──┘         (+)── e ──(square)── L
          c ──┘
```

**Forward pass**: compute left to right. With `a = 2`, `b = −3`, `c = 10`: `d = −6`, `e = 4`, `L = 16`.

**Backward pass**: compute right to left. Each node receives the gradient of `L` with respect to its output, multiplies it by its own **local derivative**, and passes the result to its inputs.

| Node | Local rule | Gradient |
|---|---|---|
| `L = e²` | `dL/de = 2e` | 8 |
| `e = d + c` | Addition passes the gradient through unchanged | `dL/dd = 8`, `dL/dc = 8` |
| `d = a·b` | Each input's gradient is the *other* input times the incoming gradient | `dL/da = 8·(−3) = −24`, `dL/db = 8·2 = 16` |

Three rules cover most of what you will ever meet:

- **Addition** copies the gradient to both inputs.
- **Multiplication** swaps: each input gets the incoming gradient times the other input.
- **A value used in two places** receives the *sum* of the gradients from both.

Every node needs to know only its own local derivative. That locality is why frameworks can differentiate any program built from known operations.

### The network

A two-layer classifier, with the shape of every quantity:

```
x                         (batch, inputs)
z1 = x W1 + b1            (batch, hidden)       W1: (inputs, hidden)
h  = tanh(z1)             (batch, hidden)
z2 = h W2 + b2            (batch, classes)      W2: (hidden, classes)     the logits
p  = softmax(z2)          (batch, classes)
loss = mean of −log p[correct class]
```

### The backward pass, step by step

Work from the loss back toward the input. Name each gradient after the quantity it is with respect to: `dz2` means `∂loss/∂z2`, and it has the same shape as `z2`.

**Step 1: through softmax and cross-entropy.** Deriving these two together gives one of the neatest results in the field:

```
dz2 = (p − one_hot(y)) / batch
```

The gradient at the logits is simply *predicted probabilities minus the target*. If the model gave the right class probability 0.7, that logit's gradient is `0.7 − 1 = −0.3`: push it up. A wrong class with probability 0.2 gets `+0.2`: push it down. The error itself is the gradient.

**Step 2: through `z2 = h W2 + b2`.**

```
dW2 = hᵀ @ dz2            (hidden, classes)     same shape as W2
db2 = dz2 summed over the batch
dh  = dz2 @ W2ᵀ           (batch, hidden)       same shape as h
```

You do not need to memorize these. **Let the shapes derive them.** `dW2` must have the shape of `W2`, which is `(hidden, classes)`. The pieces available are `h`, shaped `(batch, hidden)`, and `dz2`, shaped `(batch, classes)`. The only way to combine them into `(hidden, classes)` is `hᵀ @ dz2`. The same reasoning gives `dh = dz2 @ W2ᵀ`.

The bias was broadcast across the batch in the forward pass, so in the backward pass its gradients are summed over the batch: a value used in many places collects the sum.

**Step 3: through `h = tanh(z1)`.** An element-wise function multiplies by its local slope, element by element:

```
dz1 = dh * (1 − h²)       (batch, hidden)
```

**Step 4: through `z1 = x W1 + b1`.** The same pattern as step 2:

```
dW1 = xᵀ @ dz1            (inputs, hidden)
db1 = dz1 summed over the batch
```

That is the whole algorithm. Two patterns repeat for any depth: a linear layer (transpose and multiply) and an activation (multiply by the local slope).

### Why it is efficient

`dz2` is computed once and reused for `dW2`, `db2` and `dh`. `dh` is reused for everything in the first layer. Each intermediate gradient is computed once, so one backward pass costs about as much as one forward pass, regardless of how many parameters there are. Compare that with the numerical gradient from lesson 3.3, which needs two forward passes *per parameter*.

The price is memory: the backward pass needs `x`, `h` and `p` from the forward pass, so they must be kept. This is why training uses several times more memory than inference, and why memory grows with batch size and depth.

## Build it from scratch

[backprop_by_hand.py](backprop_by_hand.py), tested in [test_backprop_by_hand.py](test_backprop_by_hand.py).

The backward pass is the four steps above, ten lines:

```python
dz2 = p.copy()
dz2[np.arange(n), y] -= 1          # probabilities minus one-hot
dz2 /= n

dW2 = h.T @ dz2
db2 = dz2.sum(axis=0)
dh = dz2 @ params["W2"].T

dz1 = dh * (1 - h ** 2)            # tanh'

dW1 = x.T @ dz1
db1 = dz1.sum(axis=0)
```

The test that matters is `test_backward_matches_numerical_gradients`. It computes every gradient the slow, trustworthy way, by nudging each parameter and re-running the forward pass, and requires the analytic ones to agree to a relative error under 10⁻⁷. When you write a backward pass, this check is not optional; a wrong gradient often still trains, just worse, and you will not notice.

Then train it on XOR, the classic problem that no single straight line can solve:

```bash
uv run python tracks/03-math/lessons/04-backpropagation-by-hand/backprop_by_hand.py
```

```
loss: 0.903 at the start, 0.0009 after 2000 steps
predictions for XOR: [0, 1, 1, 0] (targets [0, 1, 1, 0])
```

The last test removes the hidden layer and trains a single linear layer on the same data. It cannot exceed 75% accuracy however long it trains. The hidden layer's non-linearity is what makes XOR learnable, the point lesson 3.1 made about stacked linear layers.

## In production

- PyTorch and JAX build the computation graph as your code runs and generate the backward pass automatically. Lesson 4.5 builds a small version of that engine; lesson 4.6 uses the real one.
- Activations are stored during the forward pass for use in the backward pass. Techniques such as gradient checkpointing trade computation for memory by recomputing them instead.
- Inference needs no backward pass, so frameworks let you switch off gradient tracking (`torch.no_grad()`), saving memory and time.
- In a transformer the same two patterns apply, with attention and normalization as additional node types. Nothing conceptually new is needed.

## Pitfalls

- **A gradient whose shape differs from its parameter's.** Always wrong. Check shapes first.
- **Forgetting to sum the bias gradient over the batch.**
- **Forgetting the `1 / batch`** from the mean in the loss. The gradients are then too large by a factor of the batch size, which acts like a learning rate that depends on batch size.
- **Using the wrong cached value.** `tanh'` needs `h`, the output; ReLU's derivative needs `z1`, the input.
- **Not running a gradient check.** Subtle errors do not stop training; they just make it worse.
- **Initializing all weights to zero.** Every hidden unit then computes the same thing and receives the same gradient, so they never differ. Random initialization breaks the symmetry.
- **Taking `log(0)`.** If a predicted probability is exactly zero the loss is infinite. Libraries compute cross-entropy from logits to avoid it.

## Exercises

See [exercises.md](exercises.md). Solutions: [backprop_by_hand_solutions.py](backprop_by_hand_solutions.py).

## Quiz

1. In a backward pass, what does a node multiply the incoming gradient by?
2. How do addition and multiplication nodes route gradients?
3. What is the gradient of softmax plus cross-entropy with respect to the logits?
4. `h` has shape `(32, 64)` and `dz2` has shape `(32, 10)`. What is the formula for `dW2`, and its shape?
5. Why does training need more memory than inference?
6. Why can a network with no hidden non-linearity not learn XOR?

<details>
<summary>Answers</summary>

1. Its own local derivative.
2. Addition copies the gradient to both inputs; multiplication gives each input the gradient times the other input.
3. Predicted probabilities minus the one-hot target (divided by the batch size for a mean loss).
4. `hᵀ @ dz2`, shape `(64, 10)`.
5. The backward pass needs the intermediate values of the forward pass, so they must be stored.
6. Without a non-linearity the network is a single linear map, which can only separate classes with a straight boundary.

</details>

## Interview questions

1. **Explain backpropagation.** The chain rule applied in reverse over a computation graph; each node multiplies the incoming gradient by its local derivative; shared intermediates are computed once, giving all gradients in one pass.
2. **Derive the gradient of a linear layer.** For `z = xW + b`: `dW = xᵀ dz`, `db = Σ dz`, `dx = dz Wᵀ`; justify by shapes.
3. **Why is the gradient of softmax cross-entropy `p − y`?** Sketch the derivation or reason about it: the two functions' derivatives cancel to leave the error; note the numerical-stability reason frameworks fuse them.
4. **What is the computational cost of a backward pass?** About the same as a forward pass, independent of the number of parameters; the cost is memory for stored activations.
5. **Your loss is not decreasing. How do you check whether the gradients are right?** Gradient check on a tiny model, overfit a single batch, inspect gradient norms per layer for zeros, explosions and vanishing.
