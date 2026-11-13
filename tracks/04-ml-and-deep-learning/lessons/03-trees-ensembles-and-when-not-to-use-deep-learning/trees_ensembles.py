"""Lesson 4.3: a decision tree, a random forest and gradient boosting from scratch.

    uv run python tracks/04-ml-and-deep-learning/lessons/03-trees-ensembles-and-when-not-to-use-deep-learning/trees_ensembles.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    value: np.ndarray | float                 # a leaf's prediction (kept on inner nodes too)
    feature: int | None = None
    threshold: float = 0.0
    left: Node | None = None                  # rows with x[feature] <= threshold
    right: Node | None = None


def best_split(x: np.ndarray, y: np.ndarray, n_classes: int | None, features: np.ndarray,
               min_leaf: int) -> tuple[int, float, float] | None:
    """The (feature, threshold, impurity after splitting) that separates y best.

    For each feature, sort the rows and consider cutting between every pair of
    neighbouring values. Running totals give each candidate's impurity without
    recounting, so one feature costs a sort plus one pass.
    """
    n = len(y)
    best: tuple[int, float, float] | None = None
    n_left = np.arange(1, n)
    n_right = n - n_left
    for feature in features:
        order = np.argsort(x[:, feature], kind="stable")
        xs, ys = x[order, feature], y[order]
        if n_classes is not None:
            # Gini impurity: the chance two random rows from a group have different labels.
            counts = np.cumsum(np.eye(n_classes)[ys], axis=0)
            left, right = counts[:-1], counts[-1] - counts[:-1]
            impurity_left = 1 - ((left / n_left[:, None]) ** 2).sum(axis=1)
            impurity_right = 1 - ((right / n_right[:, None]) ** 2).sum(axis=1)
        else:
            # Variance of the targets in each group, from running sums of y and y^2.
            total, total_sq = np.cumsum(ys), np.cumsum(ys ** 2)
            impurity_left = total_sq[:-1] / n_left - (total[:-1] / n_left) ** 2
            sum_right, sq_right = total[-1] - total[:-1], total_sq[-1] - total_sq[:-1]
            impurity_right = sq_right / n_right - (sum_right / n_right) ** 2
        weighted = (n_left * impurity_left + n_right * impurity_right) / n
        allowed = (xs[1:] != xs[:-1]) & (n_left >= min_leaf) & (n_right >= min_leaf)
        if not allowed.any():
            continue
        weighted = np.where(allowed, weighted, np.inf)
        i = int(weighted.argmin())
        if best is None or weighted[i] < best[2]:
            best = (int(feature), float((xs[i] + xs[i + 1]) / 2), float(weighted[i]))
    return best


class DecisionTree:
    """A tree of yes/no questions about single features.

    classification=True predicts class probabilities (the label shares in the
    leaf); False predicts a number (the leaf's mean target).
    """

    def __init__(self, max_depth: int = 5, min_leaf: int = 1, classification: bool = True,
                 max_features: int | None = None, seed: int = 0) -> None:
        self.max_depth, self.min_leaf, self.classification = max_depth, min_leaf, classification
        self.max_features = max_features
        self._rng = np.random.default_rng(seed)

    def fit(self, x: np.ndarray, y: np.ndarray) -> DecisionTree:
        self.n_classes_ = int(y.max()) + 1 if self.classification else None
        self.n_features_ = x.shape[1]
        self.root_ = self._grow(x, y, depth=0)
        return self

    def _leaf_value(self, y: np.ndarray):
        if self.classification:
            return np.bincount(y, minlength=self.n_classes_) / len(y)
        return float(y.mean())

    def _impurity(self, y: np.ndarray) -> float:
        if self.classification:
            return float(1 - ((np.bincount(y, minlength=self.n_classes_) / len(y)) ** 2).sum())
        return float(y.var())

    def _grow(self, x: np.ndarray, y: np.ndarray, depth: int) -> Node:
        node = Node(value=self._leaf_value(y))
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or self._impurity(y) == 0:
            return node
        features = np.arange(self.n_features_)
        if self.max_features is not None:  # a random forest looks at a random subset per split
            features = self._rng.choice(features, size=self.max_features, replace=False)
        split = best_split(x, y, self.n_classes_, features, self.min_leaf)
        if split is None or split[2] >= self._impurity(y) - 1e-12:
            return node                    # no split improves on leaving the node whole
        node.feature, node.threshold = split[0], split[1]
        goes_left = x[:, node.feature] <= node.threshold
        node.left = self._grow(x[goes_left], y[goes_left], depth + 1)
        node.right = self._grow(x[~goes_left], y[~goes_left], depth + 1)
        return node

    def _predict(self, node: Node, x: np.ndarray, rows: np.ndarray, out: np.ndarray) -> None:
        if node.feature is None:
            out[rows] = node.value
            return
        goes_left = x[rows, node.feature] <= node.threshold
        self._predict(node.left, x, rows[goes_left], out)
        self._predict(node.right, x, rows[~goes_left], out)

    def predict_value(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities (n, classes), or predicted numbers (n,)."""
        shape = (len(x), self.n_classes_) if self.classification else (len(x),)
        out = np.zeros(shape)
        self._predict(self.root_, x, np.arange(len(x)), out)
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        values = self.predict_value(x)
        return values.argmax(axis=1) if self.classification else values

    def depth(self, node: Node | None = None) -> int:
        node = node or self.root_
        return 0 if node.feature is None else 1 + max(self.depth(node.left), self.depth(node.right))

    def n_leaves(self, node: Node | None = None) -> int:
        node = node or self.root_
        return 1 if node.feature is None else self.n_leaves(node.left) + self.n_leaves(node.right)


class RandomForest:
    """Many deep trees, each trained on a random resample of the rows and
    choosing each split from a random subset of features. Averaging their
    votes cancels the individual trees' overfitting."""

    def __init__(self, n_trees: int = 50, max_depth: int = 10, seed: int = 0) -> None:
        self.n_trees, self.max_depth, self.seed = n_trees, max_depth, seed

    def fit(self, x: np.ndarray, y: np.ndarray) -> RandomForest:
        rng = np.random.default_rng(self.seed)
        n_features = max(1, int(np.sqrt(x.shape[1])))
        self.trees_ = []
        n_classes = int(y.max()) + 1
        for i in range(self.n_trees):
            rows = rng.integers(len(y), size=len(y))          # bootstrap: sample with replacement
            tree = DecisionTree(self.max_depth, max_features=n_features, seed=self.seed + i)
            tree.fit(x[rows], y[rows])
            tree.n_classes_ = max(tree.n_classes_, n_classes)
            self.trees_.append(tree)
        self.n_classes_ = n_classes
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        total = np.zeros((len(x), self.n_classes_))
        for tree in self.trees_:
            values = tree.predict_value(x)
            total[:, :values.shape[1]] += values
        return total / self.n_trees

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


class GradientBoosting:
    """Binary classification by adding many small trees, each one trained to
    correct the errors of the sum so far.

    The model keeps a score F(x), turned into a probability by a sigmoid.
    Each round fits a shallow regression tree to the residuals y - p, which
    are the negative gradient of the log loss, and adds a fraction of it to F.
    It is gradient descent where each step is a tree.
    """

    def __init__(self, n_trees: int = 100, learning_rate: float = 0.3, max_depth: int = 3) -> None:
        self.n_trees, self.learning_rate, self.max_depth = n_trees, learning_rate, max_depth

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def fit(self, x: np.ndarray, y: np.ndarray) -> GradientBoosting:
        positive = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        self.initial_ = float(np.log(positive / (1 - positive)))   # start from the base rate
        score = np.full(len(y), self.initial_)
        self.trees_: list[DecisionTree] = []
        self.losses: list[float] = []
        for _ in range(self.n_trees):
            p = self._sigmoid(score)
            self.losses.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
            tree = DecisionTree(self.max_depth, classification=False).fit(x, y - p)
            score += self.learning_rate * tree.predict(x)
            self.trees_.append(tree)
        return self

    def predict_proba(self, x: np.ndarray, n_trees: int | None = None) -> np.ndarray:
        score = np.full(len(x), self.initial_)
        for tree in self.trees_[:n_trees]:
            score += self.learning_rate * tree.predict(x)
        return self._sigmoid(score)

    def predict(self, x: np.ndarray, n_trees: int | None = None) -> np.ndarray:
        return (self.predict_proba(x, n_trees) >= 0.5).astype(int)


def make_loans(n: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """A synthetic tabular dataset of the kind businesses actually have.

    Features are on wildly different scales, some are irrelevant, and the label
    depends on thresholds and combinations of features, with 5% label noise.
    """
    rng = np.random.default_rng(seed)
    income = rng.lognormal(mean=10.8, sigma=0.5, size=n)           # tens of thousands
    age = rng.integers(21, 70, size=n).astype(float)
    debt_ratio = rng.beta(2, 4, size=n)                            # between 0 and 1
    late_payments = rng.poisson(1.0, size=n).astype(float)
    noise = rng.normal(size=(n, 4)) * [1, 100, 0.01, 10_000]       # four irrelevant columns
    default = ((debt_ratio > 0.4) & (income < 50_000)) | (late_payments >= 3)
    flipped = rng.random(n) < 0.05
    y = (default ^ flipped).astype(int)
    names = ["income", "age", "debt_ratio", "late_payments", "noise_a", "noise_b", "noise_c", "noise_d"]
    return np.column_stack([income, age, debt_ratio, late_payments, noise]), y, names


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    x, y, _ = make_loans()
    x_train, y_train, x_test, y_test = x[:2400], y[:2400], x[2400:], y[2400:]
    scaler = StandardScaler().fit(x_train)
    scaled_train, scaled_test = scaler.transform(x_train), scaler.transform(x_test)

    def report(name, predictions):
        print(f"  {name:38} {np.mean(predictions == y_test):.1%}")

    print(f"loan default, {len(y_test)} test rows; 5% of labels are noise, so 95% is the ceiling")
    report("always predict the majority class", np.full(len(y_test), np.bincount(y_train).argmax()))
    report("logistic regression (scaled)", LogisticRegression(max_iter=1000).fit(scaled_train, y_train).predict(scaled_test))
    report("neural network, raw features", MLPClassifier(max_iter=500, random_state=0).fit(x_train, y_train).predict(x_test))
    report("neural network, scaled features", MLPClassifier(max_iter=500, random_state=0).fit(scaled_train, y_train).predict(scaled_test))
    report("one decision tree, depth 4", DecisionTree(max_depth=4).fit(x_train, y_train).predict(x_test))
    report("one decision tree, depth 20", DecisionTree(max_depth=20).fit(x_train, y_train).predict(x_test))
    report("random forest, 50 trees", RandomForest(50).fit(x_train, y_train).predict(x_test))
    report("gradient boosting, 100 trees", GradientBoosting(100).fit(x_train, y_train).predict(x_test))
