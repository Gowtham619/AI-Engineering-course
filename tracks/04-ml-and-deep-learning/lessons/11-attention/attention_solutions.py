"""Solutions to the coding exercises for lesson 4.11."""
from __future__ import annotations

import math

import numpy as np

from attention import attention


def padding_mask(lengths: list[int], max_length: int) -> np.ndarray:
    """Exercise 1: (batch, max_length) booleans, True where a real token is."""
    return np.arange(max_length)[None, :] < np.array(lengths)[:, None]


def combined_mask(length: int, real_length: int) -> np.ndarray:
    """Exercise 1: a causal mask that also hides padding positions.

    (length, length): position i may attend to position j only if j <= i and
    j is a real token.
    """
    causal = np.tril(np.ones((length, length), dtype=bool))
    real = np.arange(length) < real_length
    return causal & real[None, :]


def sinusoidal_positions(length: int, d_model: int) -> np.ndarray:
    """Exercise 2: the fixed position encodings from the original transformer paper.

    Each position gets a vector of sines and cosines at geometrically spaced
    frequencies: fast-changing in the first dimensions, slow in the last.
    """
    positions = np.arange(length)[:, None]
    frequencies = np.exp(-math.log(10_000) * np.arange(0, d_model, 2) / d_model)
    encoding = np.zeros((length, d_model))
    encoding[:, 0::2] = np.sin(positions * frequencies)
    encoding[:, 1::2] = np.cos(positions * frequencies)
    return encoding


def cross_attention(decoder_states: np.ndarray, encoder_states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 3: queries come from one sequence, keys and values from another."""
    return attention(decoder_states, encoder_states, encoder_states)


def attention_cost(length: int, d_model: int) -> dict[str, int]:
    """Exercise 4: the size of the two main quantities in one self-attention layer."""
    return {"score_entries": length * length,                 # one score per pair of positions
            "multiplications": length * length * d_model}     # each score is a d_model-long dot product


def attention_entropy(weights: np.ndarray) -> np.ndarray:
    """Exercise 5: how spread out each row of attention weights is, in bits.

    0 means all weight on one position; log2(n) means spread evenly over n.
    """
    safe = np.where(weights > 0, weights, 1.0)
    return -(weights * np.log2(safe)).sum(axis=-1)
