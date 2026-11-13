# 4.5 Autograd from scratch

**Time:** about 3.5 hours. **Prerequisites:** 3.4, 2.7.

**After this lesson you can:**

- Explain how automatic differentiation works
- Build a scalar autograd engine and a neural network on top of it
- Say why gradients must be accumulated and then zeroed
- Read PyTorch's training loop and know what each line does underneath

## Why it matters

In lesson 3.4 you derived a backward pass by hand for one specific network. Change the architecture and you would have to derive it again. Nobody does that. **Automatic differentiation** computes gradients for any computation, automatically, and it is the technology that makes modern deep learning practical: every model you will train or fine-tune relies on it.

It is also not complicated. The engine in this lesson is about 100 lines, and it has the same design as PyTorch's. After building it, `loss.backward()` stops being magic, and so do the bugs around it: gradients that are `None`, gradients that double every step, memory that grows without limit.

## Concept

### The idea

Lesson 3.4 established two facts:

1. Any computation is a graph of simple operations.
2. Each operation knows its **local derivative**, and the chain rule multiplies those along the graph.

Automatic differentiation makes that mechanical. Wrap every number in an object that records:

- its **value**;
- the **inputs** it was computed from;
- a small function that, given the gradient of the final result with respect to *this* object, **passes the right share back to those inputs**.

Run your computation normally. The graph is recorded as a side effect. Then call `backward()` on the result, and the gradients flow back through the recorded graph.

You write only the forward computation. The backward pass comes for free.

### One operation

Multiplication, `out = a * b`. If `out` receives a gradient `g` (meaning the final result changes by `g` per unit change in `out`), then by the chain rule:

- `a` should receive `b × g`, because `∂out/∂a = b`;
- `b` should receive `a × g`.

In code:

```python
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), "*")

    def backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad

    out._backward = backward
    return out
```

Every operation follows this pattern: compute the result, remember the inputs, define how to push gradient back. Addition passes the gradient through unchanged to both inputs. `tanh` multiplies by `1 − tanh²`. That is the entire rule book, the same table as lesson 3.4.

### Why `+=` and not `=`

A value can be used in more than one place. In `a * a`, the same `a` is both inputs. In a network, one weight affects the loss through every example in the batch.

Lesson 3.4's third rule said a value used in two places receives the **sum** of the gradients from both. So each `backward` function *adds* to `.grad` instead of overwriting it.

That has a consequence you will meet in PyTorch on your first day: **gradients accumulate across calls to `backward()`**. If you do not reset them to zero before the next backward pass, the new gradients are added to the old ones and the update is wrong. Hence the `zero_grad()` call in every training loop.

### The order of the backward pass

A node must have received *all* of its gradient, from every place it is used, before it passes any back. Otherwise it would pass on an incomplete value.

The fix is to process nodes in an order where each one comes after everything that depends on it. That is a **topological sort** of the graph (lesson 2.7), reversed:

```python
def backward(self):
    order, visited = [], set()

    def build(node):
        if id(node) not in visited:
            visited.add(id(node))
            for parent in node._parents:
                build(parent)
            order.append(node)          # appended after all of its inputs

    build(self)
    self.grad = 1.0                      # d(self)/d(self)
    for node in reversed(order):         # outputs first, inputs last
        node._backward()
```

Starting the final node's gradient at 1 is the base case: the result changes by 1 when it changes by 1.

### Worked example

Lesson 3.4's graph, `L = (a·b + c)²` with `a = 2`, `b = −3`, `c = 10`. By hand the gradients were −24, 16 and 8. With the engine:

```python
a, b, c = Value(2.0), Value(-3.0), Value(10.0)
loss = (a * b + c) ** 2
loss.backward()
a.grad, b.grad, c.grad      # (-24.0, 16.0, 8.0)
```

Three lines, no derivation.

### Reverse mode, and why

This is **reverse-mode** automatic differentiation: one backward sweep gives the gradient of *one* output with respect to *every* input. A neural network has one output that matters, the loss, and millions of inputs, the parameters. Reverse mode gets all those gradients for roughly the cost of one extra forward pass. That asymmetry is exactly what training needs.

It is distinct from two things it is often confused with:

- **Numerical differentiation** (lesson 3.3): approximate, and needs two forward passes per parameter.
- **Symbolic differentiation**: manipulates formulas, as a computer algebra system does, and produces expressions that grow unmanageably.

Automatic differentiation is exact, to floating-point precision, and efficient.

### From numbers to a network

Once `Value` supports arithmetic and `tanh`, a neuron is ordinary Python:

```python
total = sum((w * x for w, x in zip(self.weights, inputs)), self.bias)
return total.tanh()
```

A layer is a list of neurons; a network is a list of layers. Because they are built from `Value` objects, the whole network is differentiable without one extra line of gradient code.

### The training loop

```python
for _ in range(steps):
    predictions = [model(x)[0] for x in xs]           # 1. forward
    loss = mean squared error of predictions           # 2. loss
    model.zero_grad()                                  # 3. clear old gradients
    loss.backward()                                    # 4. backward
    for p in model.parameters():                       # 5. update
        p.data -= learning_rate * p.grad
```

Memorize these five steps. In PyTorch they are `model(x)`, `loss_fn(...)`, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`: the same loop, with the same meaning, in every training script you will ever read.

## Build it from scratch

[autograd_engine.py](autograd_engine.py), tested in [test_autograd_engine.py](test_autograd_engine.py). Run it:

```bash
uv run python tracks/04-ml-and-deep-learning/lessons/05-autograd-from-scratch/autograd_engine.py
```

```
L = (a*b + c)^2 = 16.0
dL/da = -24.0, dL/db = 16.0, dL/dc = 8.0   (by hand in lesson 3.4: -24, 16, 8)

XOR: 33 parameters, loss 1.181 -> 0.00000
predictions: [-1.0, 1.0, 1.0, -1.0] targets: [-1.0, 1.0, 1.0, -1.0]
```

Seven operations carry a hand-written backward rule: add, multiply, power, `tanh`, `relu`, `exp` and `log`. Everything else is defined in terms of them and needs none:

```python
def __neg__(self):            return self * -1
def __sub__(self, other):     return self + (-other)
def __truediv__(self, other): return self * other ** -1
```

Subtraction is addition of a negation; division is multiplication by a power of −1. Their gradients follow automatically from the primitives. This is how a framework supports hundreds of operations: a small core of primitives, each with a backward rule, and everything else composed from them.

The tests establish correctness three ways: against hand-computed values, against numerical derivatives for five different expressions, and against PyTorch itself, where the gradients agree to ten decimal places.

Two tests encode the behaviours that surprise people:

- `test_a_value_used_twice_collects_both_gradients`: `(a * a).backward()` gives `a.grad = 6` for `a = 3`. With `=` instead of `+=` it would give 3.
- `test_gradients_accumulate_until_zeroed`: calling `backward()` twice without `zero_grad()` doubles every gradient.

## In production

- **PyTorch** has this same design, with **tensors** in place of scalars. One `Value` here is one number, so a network with a million weights would create millions of Python objects per forward pass. A tensor holds a whole array, and each operation's forward and backward are implemented in optimized code on CPU or GPU. Project P05 builds the tensor version.
- In PyTorch the graph is built as the code runs ("define-by-run"), as here, so ordinary Python control flow, loops and conditionals, is differentiable.
- **`requires_grad`** marks which tensors need gradients. Inputs and labels do not.
- **`torch.no_grad()`** turns recording off for inference: no graph is built, saving memory and time.
- **`.detach()`** cuts a value out of the graph, so no gradient flows through it.
- The recorded graph holds every intermediate value until `backward()` is done, which is why training uses far more memory than inference (lesson 3.4).
- **JAX** takes a functional approach to the same mathematics: you transform a function into its gradient function.

## Pitfalls

- **Forgetting `zero_grad()`.** Gradients from previous steps pile up. Training behaves erratically or diverges.
- **Overwriting instead of accumulating** in a custom backward rule. Wrong whenever a value is used more than once.
- **Updating parameters by creating new objects.** `p = p - lr * p.grad` builds a new graph node; the model still holds the old parameter. Modify the data in place: `p.data -= …`.
- **Keeping references to the loss across steps**, for example appending the loss object itself to a list instead of its number. The whole graph stays alive and memory grows every step. Store `loss.data`, or in PyTorch `loss.item()`.
- **Calling `backward()` on a non-scalar** without saying what to do with it. A gradient is defined for a single output.
- **Non-differentiable steps** such as `argmax`, rounding or sampling. Gradient is zero or undefined through them.
- **Deep recursion** in the topological sort on very long graphs. Real engines use an iterative version.

## Exercises

See [exercises.md](exercises.md). Solutions: [autograd_engine_solutions.py](autograd_engine_solutions.py).

## Quiz

1. What three things does each `Value` store, besides its gradient?
2. For `out = a * b`, what does the backward rule add to `a.grad`?
3. Why do backward rules use `+=`?
4. Why must nodes be processed in reverse topological order?
5. Why is reverse mode the right choice for training neural networks?
6. What goes wrong if you skip `zero_grad()`?

<details>
<summary>Answers</summary>

1. Its numeric value, the values it was computed from, and a function that passes gradient back to them.
2. `b.data × out.grad`.
3. A value used in several places must sum the gradient contributions from all of them.
4. So that each node has received its complete gradient before passing any of it to its inputs.
5. One backward pass gives the gradient of a single output, the loss, with respect to all parameters at once.
6. New gradients are added to the previous step's, so the update uses a wrong, growing gradient.

</details>

## Interview questions

1. **How does automatic differentiation work?** Record the computation as a graph of primitive operations, each with a known local derivative; traverse it in reverse topological order applying the chain rule and accumulating gradients.
2. **Forward mode versus reverse mode.** Forward computes derivatives with respect to one input per pass; reverse computes derivatives of one output with respect to all inputs per pass; training has one loss and many parameters.
3. **Why do you call `optimizer.zero_grad()`?** Gradients accumulate by design, to support values used many times and gradient accumulation across batches; they must be cleared between independent steps.
4. **How is automatic differentiation different from numerical and symbolic differentiation?** Exact rather than approximate, one pass rather than two per parameter, and it evaluates numbers along the way instead of building formulas.
5. **What do `torch.no_grad()` and `.detach()` do?** Disable graph recording in a block; remove a tensor from the graph so no gradient flows through it.
6. **Your training loop's memory use grows every iteration. Why?** Something is holding references to graph nodes across iterations, typically accumulated loss tensors; store plain numbers instead.
