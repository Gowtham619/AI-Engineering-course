"""Solutions to the coding exercises for lesson 3.6."""
from __future__ import annotations

import numpy as np

from sampling import sample_next_token, softmax


def entropy_bits(probabilities: np.ndarray) -> float:
    """Exercise 1: how spread out a distribution is, in bits."""
    p = probabilities[probabilities > 0]
    return float(-(p * np.log2(p)).sum())


def temperature_for_top_probability(logits: np.ndarray, target: float) -> float:
    """Exercise 2: the temperature at which the top token's probability equals target.

    Raising the temperature only ever lowers the top probability, so binary
    search (lesson 2.5) finds the crossing point.
    """
    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = (lo * hi) ** 0.5            # search on a log scale
        if softmax(logits, mid).max() > target:
            lo = mid                      # still too sharp: heat it up
        else:
            hi = mid
    return (lo * hi) ** 0.5


def apply_repetition_penalty(logits: np.ndarray, previous_tokens: list[int],
                             penalty: float) -> np.ndarray:
    """Exercise 3: make tokens that were already generated less likely.

    Positive logits are divided by the penalty and negative ones multiplied,
    so the score always moves down.
    """
    adjusted = np.asarray(logits, dtype=float).copy()
    for token in set(previous_tokens):
        adjusted[token] = adjusted[token] / penalty if adjusted[token] > 0 else adjusted[token] * penalty
    return adjusted


def gumbel_max_sample(logits: np.ndarray, rng: np.random.Generator) -> int:
    """Exercise 4: add Gumbel noise to the logits and take the argmax.

    This draws from exactly softmax(logits), with no normalization needed.
    """
    noise = -np.log(-np.log(rng.random(len(logits))))
    return int(np.argmax(logits + noise))


def generate(logits_for, length: int, seed: int, **sampling) -> list[int]:
    """Exercise 5: a full generation loop. `logits_for(tokens)` plays the model."""
    rng = np.random.default_rng(seed)
    tokens: list[int] = []
    for _ in range(length):
        tokens.append(sample_next_token(logits_for(tokens), rng, **sampling))
    return tokens
