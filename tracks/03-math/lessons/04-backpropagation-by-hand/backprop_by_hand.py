"""Lesson 3.4: backpropagation through a two-layer network, written out by hand.

    uv run python tracks/03-math/lessons/04-backpropagation-by-hand/backprop_by_hand.py
"""
from __future__ import annotations

import numpy as np

Params = dict[str, np.ndarray]


def init_params(n_inputs: int, n_hidden: int, n_outputs: int, seed: int = 0) -> Params:
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(scale=1.0, size=(n_inputs, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(scale=1.0, size=(n_hidden, n_outputs)),
        "b2": np.zeros(n_outputs),
    }


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def forward(params: Params, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute class probabilities, keeping every intermediate value.

        z1 = x W1 + b1      (batch, hidden)
        h  = tanh(z1)       (batch, hidden)
        z2 = h W2 + b2      (batch, classes)    the "logits"
        p  = softmax(z2)    (batch, classes)

    The backward pass needs x, h and p, so they are returned in a cache.
    """
    z1 = x @ params["W1"] + params["b1"]
    h = np.tanh(z1)
    z2 = h @ params["W2"] + params["b2"]
    p = softmax(z2)
    return p, {"x": x, "h": h, "p": p}


def cross_entropy(p: np.ndarray, y: np.ndarray) -> float:
    """Mean of -log(probability given to the correct class). y holds class indices."""
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def backward(params: Params, cache: dict[str, np.ndarray], y: np.ndarray) -> Params:
    """Gradients of the loss with respect to every parameter.

    Walk the forward pass in reverse. At each step, multiply the gradient
    arriving from above by that step's local derivative.
    """
    x, h, p = cache["x"], cache["h"], cache["p"]
    n = len(y)

    # Softmax followed by cross-entropy has a famously simple gradient:
    # the predicted probabilities minus the one-hot target.
    dz2 = p.copy()
    dz2[np.arange(n), y] -= 1
    dz2 /= n                                  # (batch, classes)

    # z2 = h W2 + b2
    dW2 = h.T @ dz2                           # (hidden, classes): matches W2
    db2 = dz2.sum(axis=0)                     # the bias was broadcast, so its gradients add up
    dh = dz2 @ params["W2"].T                 # (batch, hidden): pass the gradient back to h

    # h = tanh(z1), and tanh'(z1) = 1 - h^2
    dz1 = dh * (1 - h ** 2)                   # (batch, hidden)

    # z1 = x W1 + b1
    dW1 = x.T @ dz1                           # (inputs, hidden): matches W1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def loss_fn(params: Params, x: np.ndarray, y: np.ndarray) -> float:
    return cross_entropy(forward(params, x)[0], y)


def numerical_gradients(params: Params, x: np.ndarray, y: np.ndarray, h: float = 1e-5) -> Params:
    """Slow but trustworthy: nudge each number and watch the loss. Only for checking."""
    grads = {}
    for name, value in params.items():
        grad = np.zeros_like(value)
        for index in np.ndindex(*value.shape):
            original = value[index]
            value[index] = original + h
            up = loss_fn(params, x, y)
            value[index] = original - h
            down = loss_fn(params, x, y)
            value[index] = original
            grad[index] = (up - down) / (2 * h)
        grads[name] = grad
    return grads


def train(x: np.ndarray, y: np.ndarray, n_hidden: int = 8, learning_rate: float = 0.5,
          steps: int = 2000, seed: int = 0) -> tuple[Params, list[float]]:
    """Gradient descent: step every parameter a little against its gradient."""
    params = init_params(x.shape[1], n_hidden, int(y.max()) + 1, seed)
    losses = []
    for _ in range(steps):
        p, cache = forward(params, x)
        losses.append(cross_entropy(p, y))
        grads = backward(params, cache, y)
        for name in params:
            params[name] -= learning_rate * grads[name]
    return params, losses


def predict(params: Params, x: np.ndarray) -> np.ndarray:
    return forward(params, x)[0].argmax(axis=1)


XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_Y = np.array([0, 1, 1, 0])


if __name__ == "__main__":
    params, losses = train(XOR_X, XOR_Y)
    print(f"loss: {losses[0]:.3f} at the start, {losses[-1]:.4f} after {len(losses)} steps")
    print(f"predictions for XOR: {predict(params, XOR_X).tolist()} (targets {XOR_Y.tolist()})")
