"""Lesson 4.5: a reverse-mode automatic differentiation engine in about 100 lines.

    uv run python tracks/04-ml-and-deep-learning/lessons/05-autograd-from-scratch/autograd_engine.py

Every Value remembers which Values it was computed from and how to pass a
gradient back to them. Calling backward() on the final result walks that
record in reverse and fills in d(result)/d(value) for every Value involved.
"""
from __future__ import annotations

import math
import random


class Value:
    """A single number that tracks how it was computed."""

    def __init__(self, data: float, parents: tuple[Value, ...] = (), op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0                       # d(final output) / d(this value); filled in by backward()
        self._parents = parents
        self._op = op
        self._backward = lambda: None         # pushes this value's grad on to its parents

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4g}, grad={self.grad:.4g})"

    # --- operations: each computes a result and records its local derivative ---------

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def backward() -> None:
            self.grad += out.grad              # addition passes the gradient straight through
            other.grad += out.grad

        out._backward = backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def backward() -> None:
            self.grad += other.data * out.grad  # each input's gradient is the other input
            other.grad += self.data * out.grad

        out._backward = backward
        return out

    def __pow__(self, exponent: float) -> Value:
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def backward() -> None:
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def backward() -> None:
            self.grad += (1 - t ** 2) * out.grad

        out._backward = backward
        return out

    def relu(self) -> Value:
        out = Value(max(0.0, self.data), (self,), "relu")

        def backward() -> None:
            self.grad += (out.data > 0) * out.grad

        out._backward = backward
        return out

    def exp(self) -> Value:
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def backward() -> None:
            self.grad += e * out.grad

        out._backward = backward
        return out

    def log(self) -> Value:
        out = Value(math.log(self.data), (self,), "log")

        def backward() -> None:
            self.grad += out.grad / self.data

        out._backward = backward
        return out

    # Everything else is built from the operations above, so it needs no backward of its own.
    def __neg__(self) -> Value:
        return self * -1

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __truediv__(self, other: Value | float) -> Value:
        return self * (other ** -1 if isinstance(other, Value) else 1 / other)

    def __radd__(self, other: float) -> Value:
        return self + other

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __rsub__(self, other: float) -> Value:
        return Value(other) - self

    def __rtruediv__(self, other: float) -> Value:
        return Value(other) / self

    # --- the backward pass ------------------------------------------------------------

    def backward(self) -> None:
        """Fill in .grad for every Value this one depends on.

        A node may only pass its gradient back once it has received all of its
        own, from every place it was used. A topological order of the graph
        (lesson 2.7) guarantees that: visit nodes so that each comes after
        everything it depends on, then walk that list backwards.
        """
        order: list[Value] = []
        visited: set[int] = set()

        def build(node: Value) -> None:
            if id(node) not in visited:
                visited.add(id(node))
                for parent in node._parents:
                    build(parent)
                order.append(node)

        build(self)
        self.grad = 1.0                        # d(self)/d(self)
        for node in reversed(order):
            node._backward()


# --- A neural network built from Values ---------------------------------------------------

class Neuron:
    def __init__(self, n_inputs: int, rng: random.Random, activation: bool = True) -> None:
        self.weights = [Value(rng.uniform(-1, 1)) for _ in range(n_inputs)]
        self.bias = Value(0.0)
        self.activation = activation

    def __call__(self, inputs: list[Value | float]) -> Value:
        total = sum((w * x for w, x in zip(self.weights, inputs)), self.bias)
        return total.tanh() if self.activation else total

    def parameters(self) -> list[Value]:
        return [*self.weights, self.bias]


class Layer:
    def __init__(self, n_inputs: int, n_outputs: int, rng: random.Random, activation: bool = True) -> None:
        self.neurons = [Neuron(n_inputs, rng, activation) for _ in range(n_outputs)]

    def __call__(self, inputs: list[Value | float]) -> list[Value]:
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    """A multilayer perceptron: sizes [2, 8, 1] means 2 inputs, 8 hidden units, 1 output."""

    def __init__(self, sizes: list[int], seed: int = 0) -> None:
        rng = random.Random(seed)
        self.layers = [Layer(a, b, rng, activation=i < len(sizes) - 2)
                       for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]

    def __call__(self, inputs: list[Value | float]) -> list[Value]:
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0


def train(model: MLP, xs: list[list[float]], ys: list[float], steps: int = 200,
          learning_rate: float = 0.1) -> list[float]:
    """The training loop you will write for the rest of your career."""
    losses = []
    for _ in range(steps):
        predictions = [model(x)[0] for x in xs]                                        # forward
        loss = sum(((p - y) ** 2 for p, y in zip(predictions, ys)), Value(0.0)) / len(ys)
        model.zero_grad()                                                              # clear old gradients
        loss.backward()                                                                # backward
        for p in model.parameters():                                                   # update
            p.data -= learning_rate * p.grad
        losses.append(loss.data)
    return losses


if __name__ == "__main__":
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    loss = (a * b + c) ** 2
    loss.backward()
    print(f"L = (a*b + c)^2 = {loss.data}")
    print(f"dL/da = {a.grad}, dL/db = {b.grad}, dL/dc = {c.grad}   (by hand in lesson 3.4: -24, 16, 8)\n")

    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [-1.0, 1.0, 1.0, -1.0]                    # XOR, with -1 and 1 as the two classes
    model = MLP([2, 8, 1])
    losses = train(model, xs, ys)
    print(f"XOR: {len(model.parameters())} parameters, loss {losses[0]:.3f} -> {losses[-1]:.5f}")
    print("predictions:", [round(model(x)[0].data, 2) for x in xs], "targets:", ys)
