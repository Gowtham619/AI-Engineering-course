"""Solutions to the coding exercises for lesson 3.7."""
from __future__ import annotations

import numpy as np

from information_theory import entropy, kl_divergence


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Exercise 1: Jensen-Shannon divergence, a symmetric and bounded cousin of KL.

    Compare each distribution with their average. Between 0 and 1 bit.
    """
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = (p + q) / 2
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def label_smoothing_loss(predicted: np.ndarray, target_index: int, smoothing: float) -> float:
    """Exercise 2: cross-entropy against a softened target, in nats.

    The target puts 1 - smoothing on the correct class and spreads `smoothing`
    evenly over all classes, so the model is never asked for total certainty.
    """
    n = len(predicted)
    target = np.full(n, smoothing / n)
    target[target_index] += 1 - smoothing
    return float(-(target * np.log(predicted)).sum())


def perplexity_from_loss(mean_loss_nats: float) -> float:
    """Exercise 3: a training log reports the loss; perplexity is e to that power."""
    return float(np.exp(mean_loss_nats))


def text_entropy_bits_per_char(text: str) -> float:
    """Exercise 4: entropy of the character frequencies of a text."""
    _, counts = np.unique(list(text), return_counts=True)
    return entropy(counts / counts.sum())


def information_gain(parent: np.ndarray, children: list[np.ndarray]) -> float:
    """Exercise 5: how much a split reduces label entropy. Inputs are class counts."""
    parent = np.asarray(parent, dtype=float)
    total = parent.sum()
    weighted = sum(np.sum(c) / total * entropy(np.asarray(c, dtype=float) / np.sum(c))
                   for c in children)
    return entropy(parent / total) - weighted
