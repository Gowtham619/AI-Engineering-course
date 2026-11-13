"""P05 reference solution: a tensor autograd engine on NumPy, and an MLP trained with it.

    uv run python projects/P05-autograd-engine-and-mlp/solution/p05_autograd.py

Lesson 4.5's engine tracked single numbers. This one tracks whole arrays, so a
layer is one matrix multiplication instead of thousands of Python objects.
The design is unchanged: each operation computes a result and records how to
pass gradient back to its inputs.
"""
from __future__ import annotations

import numpy as np


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Undo NumPy broadcasting on the way back.

    If an input of shape (3,) was broadcast to (5, 3) in the forward pass, it
    was used 5 times, so its gradient is the sum over those 5 uses.
    """
    while grad.ndim > len(shape):                 # extra leading axes were added
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):           # axes of length 1 were stretched
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, parents: tuple[Tensor, ...] = (), op: str = "") -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._parents = parents
        self._op = op
        self._backward = lambda: None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op={self._op!r})"

    @staticmethod
    def _wrap(other) -> Tensor:
        return other if isinstance(other, Tensor) else Tensor(other)

    # --- element-wise arithmetic, with broadcasting ----------------------------------------

    def __add__(self, other) -> Tensor:
        other = self._wrap(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def backward() -> None:
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)

        out._backward = backward
        return out

    def __mul__(self, other) -> Tensor:
        other = self._wrap(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def backward() -> None:
            self.grad += unbroadcast(other.data * out.grad, self.shape)
            other.grad += unbroadcast(self.data * out.grad, other.shape)

        out._backward = backward
        return out

    def __pow__(self, exponent: float) -> Tensor:
        out = Tensor(self.data ** exponent, (self,), f"**{exponent}")

        def backward() -> None:
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = backward
        return out

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other) -> Tensor:
        return self + (-self._wrap(other))

    def __truediv__(self, other) -> Tensor:
        return self * self._wrap(other) ** -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other) -> Tensor:
        return self._wrap(other) - self

    def __rtruediv__(self, other) -> Tensor:
        return self._wrap(other) / self

    # --- matrix multiplication ---------------------------------------------------------------

    def __matmul__(self, other: Tensor) -> Tensor:
        out = Tensor(self.data @ other.data, (self, other), "@")

        def backward() -> None:
            # The rules derived from shapes in lesson 3.4.
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = backward
        return out

    # --- element-wise functions ---------------------------------------------------------------

    def relu(self) -> Tensor:
        out = Tensor(np.maximum(self.data, 0), (self,), "relu")

        def backward() -> None:
            self.grad += (self.data > 0) * out.grad

        out._backward = backward
        return out

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def backward() -> None:
            self.grad += (1 - t ** 2) * out.grad

        out._backward = backward
        return out

    def exp(self) -> Tensor:
        e = np.exp(self.data)
        out = Tensor(e, (self,), "exp")

        def backward() -> None:
            self.grad += e * out.grad

        out._backward = backward
        return out

    def log(self) -> Tensor:
        out = Tensor(np.log(self.data), (self,), "log")

        def backward() -> None:
            self.grad += out.grad / self.data

        out._backward = backward
        return out

    # --- reductions and reshaping ---------------------------------------------------------------

    def sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def backward() -> None:
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)        # put the summed axis back
            self.grad += np.broadcast_to(grad, self.shape)   # every element contributed once

        out._backward = backward
        return out

    def mean(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        count = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis, keepdims) * (1.0 / count)

    def reshape(self, *shape: int) -> Tensor:
        out = Tensor(self.data.reshape(shape), (self,), "reshape")

        def backward() -> None:
            self.grad += out.grad.reshape(self.shape)

        out._backward = backward
        return out

    # --- the backward pass -----------------------------------------------------------------------

    def backward(self) -> None:
        if self.data.size != 1:
            raise ValueError("backward() needs a single number; reduce with sum() or mean() first")
        order: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:                                   # iterative, so deep graphs cannot overflow the stack
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif id(node) not in visited:
                visited.add(id(node))
                stack.append((node, True))
                stack.extend((parent, False) for parent in node._parents)
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            node._backward()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean of -log softmax(logits)[target], as one fused, numerically stable operation.

    logits: (batch, classes). targets: (batch,) class indices.
    Its gradient is the famous (probabilities - one_hot) / batch.
    """
    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    rows = np.arange(len(targets))
    out = Tensor(-log_probs[rows, targets].mean(), (logits,), "cross_entropy")

    def backward() -> None:
        grad = np.exp(log_probs)
        grad[rows, targets] -= 1
        logits.grad += out.grad * grad / len(targets)

    out._backward = backward
    return out


# --- Layers -----------------------------------------------------------------------------------

class Linear:
    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator) -> None:
        # He initialization: keeps activations at a steady scale through ReLU layers (lesson 4.7).
        self.weight = Tensor(rng.normal(scale=np.sqrt(2 / n_in), size=(n_in, n_out)))
        self.bias = Tensor(np.zeros(n_out))

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class MLP:
    def __init__(self, sizes: list[int], seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.layers = [Linear(a, b, rng) for a, b in zip(sizes, sizes[1:])]

    def __call__(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = layer(x).relu()
        return self.layers[-1](x)                      # logits: no activation on the last layer

    def parameters(self) -> list[Tensor]:
        return [p for layer in self.layers for p in layer.parameters()]


# --- Optimizers --------------------------------------------------------------------------------

class SGD:
    def __init__(self, parameters: list[Tensor], learning_rate: float, momentum: float = 0.0) -> None:
        self.parameters, self.learning_rate, self.momentum = parameters, learning_rate, momentum
        self.velocities = [np.zeros_like(p.data) for p in parameters]

    def zero_grad(self) -> None:
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

    def step(self) -> None:
        for p, v in zip(self.parameters, self.velocities):
            v *= self.momentum
            v += p.grad
            p.data -= self.learning_rate * v


class Adam(SGD):
    def __init__(self, parameters: list[Tensor], learning_rate: float = 0.001, beta1: float = 0.9,
                 beta2: float = 0.999, epsilon: float = 1e-8) -> None:
        super().__init__(parameters, learning_rate)
        self.beta1, self.beta2, self.epsilon, self.t = beta1, beta2, epsilon, 0
        self.m = [np.zeros_like(p.data) for p in parameters]
        self.v = [np.zeros_like(p.data) for p in parameters]

    def step(self) -> None:
        self.t += 1
        for p, m, v in zip(self.parameters, self.m, self.v):
            m[:] = self.beta1 * m + (1 - self.beta1) * p.grad
            v[:] = self.beta2 * v + (1 - self.beta2) * p.grad ** 2
            m_hat, v_hat = m / (1 - self.beta1 ** self.t), v / (1 - self.beta2 ** self.t)
            p.data -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


# --- Training ----------------------------------------------------------------------------------

def load_digits_split(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1,797 handwritten digits, 8 x 8 pixels: 80% for training, 20% for testing."""
    from sklearn.datasets import load_digits

    data = load_digits()
    x = data.data / 16.0                                # pixel values are 0 to 16
    order = np.random.default_rng(seed).permutation(len(x))
    cut = int(0.8 * len(x))
    return x[order[:cut]], data.target[order[:cut]], x[order[cut:]], data.target[order[cut:]]


def accuracy(model: MLP, x: np.ndarray, y: np.ndarray) -> float:
    return float((model(Tensor(x)).data.argmax(axis=1) == y).mean())


def train(model: MLP, optimizer, x: np.ndarray, y: np.ndarray, epochs: int, batch_size: int = 32,
          seed: int = 0) -> list[float]:
    """Mini-batch training. Returns the mean loss of each epoch."""
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            loss = cross_entropy(model(Tensor(x[batch])), y[batch])     # forward
            optimizer.zero_grad()                                       # clear
            loss.backward()                                             # backward
            optimizer.step()                                            # update
            losses.append(float(loss.data))
        history.append(float(np.mean(losses)))
    return history


def main() -> None:
    x_train, y_train, x_test, y_test = load_digits_split()
    model = MLP([64, 64, 32, 10])
    n_parameters = sum(p.data.size for p in model.parameters())
    print(f"{len(x_train)} training digits, {len(x_test)} test digits, {n_parameters:,} parameters")
    print(f"before training: test accuracy {accuracy(model, x_test, y_test):.1%}")
    history = train(model, Adam(model.parameters(), 0.005), x_train, y_train, epochs=20)
    print(f"loss per epoch: {history[0]:.3f} -> {history[-1]:.4f}")
    print(f"after training:  train accuracy {accuracy(model, x_train, y_train):.1%}, "
          f"test accuracy {accuracy(model, x_test, y_test):.1%}")


if __name__ == "__main__":
    main()
