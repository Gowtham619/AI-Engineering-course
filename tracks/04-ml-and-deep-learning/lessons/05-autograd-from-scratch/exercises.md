# Exercises: 4.5 Autograd from scratch

Solutions are in [autograd_engine_solutions.py](autograd_engine_solutions.py). The best way to do this lesson is to close the lesson's file and rebuild `Value` yourself first, running the lesson's tests against your version.

## 0. Predict, then run

For each, write down the gradients by hand, then check with the engine.

```python
x = Value(3.0);  y = x * x * x                    # dy/dx?
a = Value(2.0);  b = Value(5.0);  y = a * b + a   # dy/da, dy/db?
x = Value(-1.0); y = (x * 2).relu()               # dy/dx?
x = Value(0.0);  y = x.tanh() * 4                 # dy/dx?
```

<details>
<summary>Answers</summary>

27 (`3x²`). `dy/da = b + 1 = 6`, `dy/db = a = 2`. 0, because the ReLU's input is negative, so no gradient passes. 4, because `tanh'(0) = 1`.

</details>

## 1. Add an operation

Write `sigmoid(x)` as a new primitive: compute the value and define its backward rule, `s(1 − s)` times the incoming gradient. Verify the gradient numerically. You could also have written sigmoid as `1 / (1 + (-x).exp())` using existing operations. What does a dedicated primitive gain?

<details>
<summary>Answer</summary>

One graph node instead of four, so less memory and time, and better numerical behaviour: the composed version computes `exp(-x)`, which overflows for large negative `x`, while a dedicated implementation can be written stably. Frameworks provide fused primitives for the same reasons, cross-entropy from logits being the most important.

</details>

## 2. Look at the graph

Write `graph_size(root)` returning the number of nodes and edges behind a value, and `describe(root)` returning one line per node in dependency order, such as `v2 = *(v0, v1) = 6`. Run them on `(a * b + a).tanh()`, then on the output of `MLP([2, 8, 1])` for one input. How many nodes does a 33-parameter network create for a single example? What does that tell you about using scalar values for a real network?

## 3. Cross-entropy from existing operations

Write `softmax_cross_entropy(logits, target)` for a list of `Value` logits using only `exp`, `log`, addition and division. Call `backward()` and confirm the gradients at the logits are `probabilities − one_hot(target)`, the result derived by hand in lesson 3.4. You did not write that rule anywhere. Where did it come from?

<details>
<summary>Answer</summary>

From the chain rule applied automatically through `exp`, the sum, the division and `log`. The engine never knew the shortcut; composing the primitives' local derivatives produces it. This is the point of automatic differentiation: correct gradients for any composition, including ones nobody derived.

</details>

## 4. Momentum

Write `sgd_step(parameters, learning_rate, momentum, velocities)` implementing lesson 3.8's momentum update on a list of `Value` parameters. Train the XOR network with plain SGD and with momentum 0.9, and compare how many steps each needs to reach a loss of 0.01.

## 5. Find the bugs

Each snippet has one bug. Say what goes wrong and fix it.

```python
# A
for step in range(100):
    loss = compute_loss(model)
    loss.backward()
    for p in model.parameters():
        p.data -= 0.1 * p.grad

# B
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), "*")
    def backward():
        self.grad = other.data * out.grad
        other.grad = self.data * out.grad
    out._backward = backward
    return out

# C
for p in model.parameters():
    p = p - 0.1 * p.grad

# D
history = []
for step in range(10_000):
    loss = compute_loss(model)
    history.append(loss)
    ...
```

<details>
<summary>Answers</summary>

A: no `zero_grad()`, so gradients accumulate across steps. B: `=` instead of `+=`, so a value used more than once keeps only the last contribution; `a * a` gives the wrong gradient. C: this rebinds the local name `p` to a new `Value` and leaves the model's parameter untouched; update `p.data` in place. D: storing the loss object keeps its entire graph alive, so memory grows with every step; store `loss.data`.

</details>

## 6. Stretch: a circle classifier

Generate 100 points in the plane, labelled +1 inside a circle of radius 1 and −1 outside. Train `MLP([2, 16, 16, 1])` on them and plot the decision boundary. Time one training step. Then estimate how long one step would take for a network with a million parameters on this engine, and explain why project P05 switches from scalars to arrays.
