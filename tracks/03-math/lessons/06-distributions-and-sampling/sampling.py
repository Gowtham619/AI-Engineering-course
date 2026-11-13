"""Lesson 3.6: distributions and how a language model picks its next token.

    uv run python tracks/03-math/lessons/06-distributions-and-sampling/sampling.py
"""
from __future__ import annotations

import math

import numpy as np


def gaussian_pdf(x: float, mean: float = 0.0, std: float = 1.0) -> float:
    """Density of the normal distribution: the bell curve."""
    return math.exp(-0.5 * ((x - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi))


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Turn raw scores (logits) into probabilities.

    Dividing by the temperature first reshapes the distribution: below 1
    sharpens it towards the top choice, above 1 flattens it towards uniform.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive; use greedy() for temperature 0")
    scaled = np.asarray(logits, dtype=float) / temperature
    e = np.exp(scaled - scaled.max())
    return e / e.sum()


def greedy(logits: np.ndarray) -> int:
    """Always the most likely token. Deterministic; the limit of temperature -> 0."""
    return int(np.argmax(logits))


def sample_categorical(probabilities: np.ndarray, rng: np.random.Generator) -> int:
    """Draw an index with the given probabilities, by the inverse-CDF method.

    Lay the probabilities end to end along [0, 1), throw a dart, and return
    the segment it lands in.
    """
    return int(np.searchsorted(np.cumsum(probabilities), rng.random(), side="right"))


def top_k_filter(probabilities: np.ndarray, k: int) -> np.ndarray:
    """Keep the k most likely tokens, zero the rest, and renormalize."""
    if k >= len(probabilities):
        return probabilities
    top = np.argsort(-probabilities, kind="stable")[:k]   # exactly k, even when values tie
    kept = np.zeros_like(probabilities)
    kept[top] = probabilities[top]
    return kept / kept.sum()


def top_p_filter(probabilities: np.ndarray, p: float) -> np.ndarray:
    """Nucleus sampling: keep the smallest set of top tokens whose total
    probability reaches p, zero the rest, and renormalize.

    Unlike top-k, the number of tokens kept adapts: few when the model is
    confident, many when it is not.
    """
    order = np.argsort(-probabilities)
    cumulative = np.cumsum(probabilities[order])
    keep_count = int(np.searchsorted(cumulative, p - 1e-12) + 1)   # include the token that crosses p
    kept = np.zeros_like(probabilities)
    kept[order[:keep_count]] = probabilities[order[:keep_count]]
    return kept / kept.sum()


def sample_next_token(logits: np.ndarray, rng: np.random.Generator, temperature: float = 1.0,
                      top_k: int | None = None, top_p: float | None = None) -> int:
    """The decoding step of a language model: logits in, one token ID out."""
    if temperature == 0:
        return greedy(logits)
    probabilities = softmax(logits, temperature)
    if top_k is not None:
        probabilities = top_k_filter(probabilities, top_k)
    if top_p is not None:
        probabilities = top_p_filter(probabilities, top_p)
    return sample_categorical(probabilities, rng)


def sample_means(draw, sample_size: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Means of many samples. Whatever `draw` looks like, these pile up into a
    bell curve as sample_size grows: the central limit theorem."""
    return np.array([draw(rng, sample_size).mean() for _ in range(n_samples)])


if __name__ == "__main__":
    tokens = ["the", "a", "cat", "dog", "zebra"]
    logits = np.array([3.0, 2.5, 1.0, 0.5, -2.0])
    print(f"{'temperature':>12}  " + "  ".join(f"{t:>6}" for t in tokens))
    for temperature in (0.2, 0.7, 1.0, 2.0):
        row = softmax(logits, temperature)
        print(f"{temperature:>12}  " + "  ".join(f"{p:6.3f}" for p in row))
    print("\ntop-k = 2:  ", np.round(top_k_filter(softmax(logits), 2), 3))
    print("top-p = 0.9:", np.round(top_p_filter(softmax(logits), 0.9), 3))
