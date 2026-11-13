"""Lesson 4.2: linear, logistic and softmax regression, trained by gradient descent.

    uv run python tracks/04-ml-and-deep-learning/lessons/02-linear-and-logistic-regression/linear_logistic.py
"""
from __future__ import annotations

import numpy as np


def standardize(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Scale every array with the training set's mean and standard deviation."""
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return [(a - mean) / std for a in (train, *others)]


class LinearRegression:
    """Predict a number: y = x w + b, minimizing mean squared error."""

    def fit_exact(self, x: np.ndarray, y: np.ndarray) -> LinearRegression:
        """Least squares has a closed-form solution. Appending a column of ones
        lets one solve find the weights and the bias together."""
        design = np.column_stack([x, np.ones(len(x))])
        solution, *_ = np.linalg.lstsq(design, y, rcond=None)
        self.w, self.b = solution[:-1], float(solution[-1])
        return self

    def fit(self, x: np.ndarray, y: np.ndarray, learning_rate: float = 0.1,
            steps: int = 1000) -> LinearRegression:
        """The same answer by gradient descent, the method that scales to
        models with no closed form."""
        self.w, self.b = np.zeros(x.shape[1]), 0.0
        self.losses: list[float] = []
        for _ in range(steps):
            error = x @ self.w + self.b - y
            self.losses.append(float(np.mean(error ** 2)))
            self.w -= learning_rate * 2 * x.T @ error / len(y)
            self.b -= learning_rate * 2 * error.mean()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w + self.b


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


class LogisticRegression:
    """Predict a probability for a yes/no label: p = sigmoid(x w + b),
    minimizing cross-entropy (log loss)."""

    def fit(self, x: np.ndarray, y: np.ndarray, learning_rate: float = 0.1, steps: int = 1000,
            l2: float = 0.0) -> LogisticRegression:
        self.w, self.b = np.zeros(x.shape[1]), 0.0
        self.losses: list[float] = []
        for _ in range(steps):
            p = sigmoid(x @ self.w + self.b)
            self.losses.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
            error = p - y                                   # the gradient at the logit: prediction - target
            self.w -= learning_rate * (x.T @ error / len(y) + l2 * self.w)
            self.b -= learning_rate * error.mean()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return sigmoid(x @ self.w + self.b)

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(int)


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class SoftmaxRegression:
    """Logistic regression for several classes: one weight vector per class,
    softmax over the scores. This is exactly the final layer of a classifier
    network, and of a language model."""

    def fit(self, x: np.ndarray, y: np.ndarray, learning_rate: float = 0.5,
            steps: int = 500) -> SoftmaxRegression:
        n_classes = int(y.max()) + 1
        self.w, self.b = np.zeros((x.shape[1], n_classes)), np.zeros(n_classes)
        one_hot = np.eye(n_classes)[y]
        self.losses: list[float] = []
        for _ in range(steps):
            p = softmax(x @ self.w + self.b)
            self.losses.append(float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))))
            error = (p - one_hot) / len(y)
            self.w -= learning_rate * x.T @ error
            self.b -= learning_rate * error.sum(axis=0)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return softmax(x @ self.w + self.b)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits

    def split(n, seed=0):
        order = np.random.default_rng(seed).permutation(n)
        return order[: int(0.8 * n)], order[int(0.8 * n):]

    data = load_diabetes()
    train, test = split(len(data.target))
    x_train, x_test = standardize(data.data[train], data.data[test])
    model = LinearRegression().fit(x_train, data.target[train])
    error = np.sqrt(np.mean((model.predict(x_test) - data.target[test]) ** 2))
    baseline = np.sqrt(np.mean((data.target[train].mean() - data.target[test]) ** 2))
    print(f"diabetes (regression):  error {error:.1f}, predicting the mean gives {baseline:.1f}")

    data = load_breast_cancer()
    train, test = split(len(data.target))
    x_train, x_test = standardize(data.data[train], data.data[test])
    model = LogisticRegression().fit(x_train, data.target[train])
    print(f"tumours (2 classes):    accuracy {np.mean(model.predict(x_test) == data.target[test]):.1%}")

    data = load_digits()
    train, test = split(len(data.target))
    x_train, x_test = standardize(data.data[train], data.data[test])
    model = SoftmaxRegression().fit(x_train, data.target[train])
    print(f"digits (10 classes):    accuracy {np.mean(model.predict(x_test) == data.target[test]):.1%}")
