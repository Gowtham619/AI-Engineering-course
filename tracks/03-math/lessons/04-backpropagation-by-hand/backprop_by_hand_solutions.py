"""Solutions to the coding exercises for lesson 3.4."""
from __future__ import annotations

import numpy as np

from backprop_by_hand import Params, backward, cross_entropy, forward, softmax


def tiny_graph(a: float, b: float, c: float) -> dict[str, float]:
    """Exercise 1: forward and backward through  d = a * b,  e = d + c,  L = e ** 2.

    Returns every value and every gradient of L.
    """
    d = a * b
    e = d + c
    loss = e ** 2
    de = 2 * e           # L = e^2
    dd = de * 1.0        # e = d + c: addition passes the gradient through unchanged
    dc = de * 1.0
    da = dd * b          # d = a * b: each input's gradient is the *other* input
    db = dd * a
    return {"d": d, "e": e, "L": loss, "dL/de": de, "dL/dd": dd, "dL/dc": dc,
            "dL/da": da, "dL/db": db}


def forward_relu(params: Params, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Exercise 2: the same network with ReLU in place of tanh."""
    z1 = x @ params["W1"] + params["b1"]
    h = np.maximum(0, z1)
    p = softmax(h @ params["W2"] + params["b2"])
    return p, {"x": x, "h": h, "p": p, "z1": z1}


def backward_relu(params: Params, cache: dict[str, np.ndarray], y: np.ndarray) -> Params:
    """Only one line changes: the local derivative of the activation."""
    x, h, p, z1 = cache["x"], cache["h"], cache["p"], cache["z1"]
    n = len(y)
    dz2 = p.copy()
    dz2[np.arange(n), y] -= 1
    dz2 /= n
    dh = dz2 @ params["W2"].T
    dz1 = dh * (z1 > 0)          # ReLU passes the gradient where it was active, blocks it elsewhere
    return {"W1": x.T @ dz1, "b1": dz1.sum(axis=0), "W2": h.T @ dz2, "b2": dz2.sum(axis=0)}


def loss_with_l2(params: Params, x: np.ndarray, y: np.ndarray, weight_decay: float) -> float:
    """Exercise 3: cross-entropy plus (weight_decay / 2) * the sum of squared weights."""
    penalty = sum(float((params[name] ** 2).sum()) for name in ("W1", "W2"))
    return cross_entropy(forward(params, x)[0], y) + 0.5 * weight_decay * penalty


def backward_with_l2(params: Params, cache: dict[str, np.ndarray], y: np.ndarray,
                     weight_decay: float) -> Params:
    """The penalty's gradient is weight_decay * W, added to each weight's gradient.
    Biases are conventionally not penalized."""
    grads = backward(params, cache, y)
    for name in ("W1", "W2"):
        grads[name] = grads[name] + weight_decay * params[name]
    return grads
