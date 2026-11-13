"""Solutions to the coding exercises for lesson 4.3."""
from __future__ import annotations

import numpy as np

from trees_ensembles import DecisionTree, GradientBoosting, Node


def gini(labels: np.ndarray) -> float:
    """Exercise 0: 1 - the sum of squared class shares."""
    if len(labels) == 0:
        return 0.0
    shares = np.bincount(labels) / len(labels)
    return float(1 - (shares ** 2).sum())


def tree_rules(tree: DecisionTree, feature_names: list[str]) -> list[str]:
    """Exercise 1: the tree as readable if/else lines, one per node."""
    lines: list[str] = []

    def walk(node: Node, indent: int) -> None:
        pad = "  " * indent
        if node.feature is None:
            value = node.value
            label = int(np.argmax(value)) if tree.classification else round(float(value), 3)
            lines.append(f"{pad}predict {label}")
            return
        lines.append(f"{pad}if {feature_names[node.feature]} <= {node.threshold:.3g}:")
        walk(node.left, indent + 1)
        lines.append(f"{pad}else:")
        walk(node.right, indent + 1)

    walk(tree.root_, 0)
    return lines


def permutation_importance(model, x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Exercise 2: how much accuracy drops when each feature's values are shuffled.

    Shuffling a column destroys its relationship with the label while keeping
    its distribution. A feature the model relies on causes a large drop.
    """
    rng = np.random.default_rng(seed)
    baseline = np.mean(model.predict(x) == y)
    drops = np.zeros(x.shape[1])
    for feature in range(x.shape[1]):
        shuffled = x.copy()
        shuffled[:, feature] = rng.permutation(shuffled[:, feature])
        drops[feature] = baseline - np.mean(model.predict(shuffled) == y)
    return drops


def best_depth(x_train, y_train, x_val, y_val, depths) -> int:
    """Exercise 3: the depth with the highest validation accuracy (ties: the shallowest)."""
    scores = [np.mean(DecisionTree(max_depth=d).fit(x_train, y_train).predict(x_val) == y_val)
              for d in depths]
    return list(depths)[int(np.argmax(scores))]


def early_stopping_round(model: GradientBoosting, x_val: np.ndarray, y_val: np.ndarray,
                         patience: int = 10) -> int:
    """Exercise 4: the number of trees after which validation loss stopped improving.

    Stop once `patience` rounds have passed with no new best.
    """
    best_loss, best_round = np.inf, 0
    for n in range(1, len(model.trees_) + 1):
        p = model.predict_proba(x_val, n)
        loss = -np.mean(y_val * np.log(p + 1e-12) + (1 - y_val) * np.log(1 - p + 1e-12))
        if loss < best_loss - 1e-6:
            best_loss, best_round = loss, n
        elif n - best_round >= patience:
            break
    return best_round
