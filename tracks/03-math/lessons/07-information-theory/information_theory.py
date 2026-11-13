"""Lesson 3.7: entropy, cross-entropy, KL divergence and perplexity."""
from __future__ import annotations

import numpy as np


def surprise(probability: float) -> float:
    """Information content in bits: how surprising an event of this probability is."""
    return float(-np.log2(probability))


def entropy(p: np.ndarray) -> float:
    """Average surprise of a distribution, in bits. Zero-probability outcomes add nothing."""
    p = np.asarray(p, dtype=float)
    nonzero = p[p > 0]
    return float(-(nonzero * np.log2(nonzero)).sum())


def cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    """Average surprise when outcomes really follow p but you predicted q, in bits.

    Infinite if q says "impossible" about something that happens.
    """
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    mask = p > 0
    if (q[mask] == 0).any():
        return float("inf")
    return float(-(p[mask] * np.log2(q[mask])).sum())


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """The extra bits paid for predicting q when the truth is p.

    Always >= 0, zero only when q equals p, and not symmetric.
    """
    return cross_entropy(p, q) - entropy(p)


def cross_entropy_loss(predicted: np.ndarray, target_index: int) -> float:
    """The classification loss: -ln(probability given to the correct class).

    With a one-hot target, cross-entropy keeps only that one term. Uses the
    natural log, as deep learning libraries do, so the unit is nats.
    """
    return float(-np.log(predicted[target_index]))


def negative_log_likelihood(token_probabilities: np.ndarray) -> float:
    """Mean of -ln p over the tokens of a text: a language model's loss."""
    return float(-np.mean(np.log(token_probabilities)))


def perplexity(token_probabilities: np.ndarray) -> float:
    """exp(mean negative log-likelihood).

    Reads as "the model was as unsure as if it were choosing uniformly among
    this many tokens at each step".
    """
    return float(np.exp(negative_log_likelihood(token_probabilities)))


def bits_per_token(token_probabilities: np.ndarray) -> float:
    return float(-np.mean(np.log2(token_probabilities)))


def mutual_information(joint: np.ndarray) -> float:
    """How many bits knowing one variable tells you about the other.

    joint[i, j] = P(X = i, Y = j). Zero exactly when X and Y are independent.
    """
    joint = np.asarray(joint, dtype=float)
    px, py = joint.sum(axis=1, keepdims=True), joint.sum(axis=0, keepdims=True)
    mask = joint > 0
    return float((joint[mask] * np.log2(joint[mask] / (px @ py)[mask])).sum())
