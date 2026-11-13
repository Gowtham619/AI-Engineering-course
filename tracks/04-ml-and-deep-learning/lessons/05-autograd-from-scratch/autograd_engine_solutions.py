"""Solutions to the coding exercises for lesson 4.5."""
from __future__ import annotations

import math

from autograd_engine import Value


def sigmoid(x: Value) -> Value:
    """Exercise 1: a new primitive operation with its own local derivative."""
    s = 1 / (1 + math.exp(-x.data))
    out = Value(s, (x,), "sigmoid")

    def backward() -> None:
        x.grad += s * (1 - s) * out.grad

    out._backward = backward
    return out


def graph_size(root: Value) -> tuple[int, int]:
    """Exercise 2: (number of nodes, number of edges) in the graph behind a value."""
    seen: set[int] = set()
    edges = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        edges += len(node._parents)
        stack.extend(node._parents)
    return len(seen), edges


def describe(root: Value) -> list[str]:
    """Exercise 2: one line per operation, inputs before the results that use them."""
    order: list[Value] = []
    seen: set[int] = set()

    def build(node: Value) -> None:
        if id(node) not in seen:
            seen.add(id(node))
            for parent in node._parents:
                build(parent)
            order.append(node)

    build(root)
    names = {id(node): f"v{i}" for i, node in enumerate(order)}
    lines = []
    for node in order:
        if node._parents:
            inputs = ", ".join(names[id(p)] for p in node._parents)
            lines.append(f"{names[id(node)]} = {node._op}({inputs}) = {node.data:.4g}")
        else:
            lines.append(f"{names[id(node)]} = {node.data:.4g}")
    return lines


def softmax_cross_entropy(logits: list[Value], target: int) -> Value:
    """Exercise 3: -log(softmax(logits)[target]), built only from existing operations."""
    exps = [logit.exp() for logit in logits]
    total = sum(exps[1:], exps[0])
    return -(exps[target] / total).log()


def sgd_step(parameters: list[Value], learning_rate: float, momentum: float,
             velocities: list[float]) -> None:
    """Exercise 4: one update of SGD with momentum (lesson 3.8). Updates in place."""
    for i, p in enumerate(parameters):
        velocities[i] = momentum * velocities[i] + p.grad
        p.data -= learning_rate * velocities[i]
