"""Solutions to the coding exercises for lesson 4.1."""
from __future__ import annotations

import numpy as np


def stratified_split(y: np.ndarray, test_fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 1: a split that keeps each class's share the same in both parts."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == label))
        n_test = round(len(indices) * test_fraction)
        test.extend(indices[:n_test])
        train.extend(indices[n_test:])
    return np.array(sorted(train)), np.array(sorted(test))


def time_split(timestamps: np.ndarray, test_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 2: train on the past, test on the future. No shuffling."""
    order = np.argsort(timestamps, kind="stable")
    cut = len(order) - round(len(order) * test_fraction)
    return order[:cut], order[cut:]


def group_split(groups: np.ndarray, test_fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 3: keep every example of a group (a user, a document) on one side."""
    unique = np.random.default_rng(seed).permutation(np.unique(groups))
    test_groups = set(unique[:round(len(unique) * test_fraction)].tolist())
    in_test = np.array([g in test_groups for g in groups.tolist()])
    return np.flatnonzero(~in_test), np.flatnonzero(in_test)


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exercise 4: the probability that a random positive scores above a random negative.

    Counting pairs directly; ties count half.
    """
    positives, negatives = scores[y_true == 1], scores[y_true == 0]
    greater = (positives[:, None] > negatives[None, :]).sum()
    ties = (positives[:, None] == negatives[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(positives) * len(negatives)))


def threshold_for_precision(y_true: np.ndarray, scores: np.ndarray, target: float) -> float | None:
    """Exercise 5: the lowest threshold whose precision reaches the target
    (lowest, because that keeps recall as high as possible)."""
    for threshold in np.sort(np.unique(scores)):
        predicted = scores >= threshold
        if predicted.sum() and (y_true[predicted] == 1).mean() >= target:
            return float(threshold)
    return None
