"""P05 starter: a tensor autograd engine on NumPy, and an MLP trained with it.

Copy this file into your own repository as p05_autograd.py and fill in the TODOs.
The brief is in ../README.md.

    uv run python p05_autograd.py
"""
from __future__ import annotations

import numpy as np


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """TODO: reduce `grad` to `shape` by summing over the axes that broadcasting
    added or stretched in the forward pass. This is the one genuinely new idea
    compared with lesson 4.5's scalar engine. Work it out on paper for
    (5, 3) -> (3,) and (5, 3) -> (5, 1) before writing it."""
    raise NotImplementedError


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

    def __add__(self, other) -> Tensor:
        """TODO: this one is done for you once unbroadcast works. Use it as the
        pattern for every other operation."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def backward() -> None:
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)

        out._backward = backward
        return out

    # TODO: __mul__, __pow__, __neg__, __sub__, __truediv__ and the reflected versions,
    #       __matmul__, relu, tanh, exp, log, sum, mean, reshape.
    #       Write a numerical gradient check FIRST and run it after each one.

    def backward(self) -> None:
        """TODO: topological order, seed the gradient with ones, walk backwards."""
        raise NotImplementedError


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """TODO: mean of -log softmax(logits)[target] as a single stable operation.
    What is its gradient with respect to the logits?"""
    raise NotImplementedError


# TODO: Linear, MLP, an optimizer (SGD with momentum and/or Adam), accuracy, train.


def load_digits_split(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1,797 handwritten digits, 8 x 8 pixels: 80% for training, 20% for testing."""
    from sklearn.datasets import load_digits

    data = load_digits()
    x = data.data / 16.0
    order = np.random.default_rng(seed).permutation(len(x))
    cut = int(0.8 * len(x))
    return x[order[:cut]], data.target[order[:cut]], x[order[cut:]], data.target[order[cut:]]


def main() -> None:
    x_train, y_train, x_test, y_test = load_digits_split()
    print(x_train.shape, y_train[:10])
    # TODO: build a model, train it, report train and test accuracy.


if __name__ == "__main__":
    main()
