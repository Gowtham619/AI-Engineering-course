"""Lesson 4.11: attention from scratch.

    uv run --group dl python tracks/04-ml-and-deep-learning/lessons/11-attention/attention.py
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

# --- The core operation, in NumPy ----------------------------------------------------------------


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def attention(queries: np.ndarray, keys: np.ndarray, values: np.ndarray,
              mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Scaled dot-product attention. Returns (output, weights).

    queries: (n_queries, d). keys: (n_keys, d). values: (n_keys, d_value).

    Each query is compared with every key by dot product. A softmax turns the
    scores into weights that sum to 1, and the output is the weighted average
    of the values: a soft lookup that blends the entries it matches.

    mask: (n_queries, n_keys) of booleans; False means "this query may not
    look at this key".
    """
    scores = queries @ keys.T / math.sqrt(queries.shape[-1])     # (n_queries, n_keys)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)                 # exp(-inf) = 0: no weight at all
    weights = softmax(scores, axis=-1)
    return weights @ values, weights


def causal_mask(n: int) -> np.ndarray:
    """Position i may look at positions 0..i, never at later ones."""
    return np.tril(np.ones((n, n), dtype=bool))


def self_attention(x: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Attention in which a sequence looks at itself: queries, keys and values all come from x."""
    return attention(x, x, x, mask)


# --- Multi-head attention, in PyTorch ---------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Several attention operations in parallel, each on its own learned
    projection of the input, so different heads can look for different things."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, time, d_model) -> (batch, heads, time, d_head)."""
        batch, time, _ = x.shape
        return x.view(batch, time, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None,
                return_weights: bool = False):
        """x: (batch, time, d_model). mask: (time, time) of booleans, True = may attend."""
        batch, time, d_model = x.shape
        q, k, v = self._split(self.query(x)), self._split(self.key(x)), self._split(self.value(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)          # (batch, heads, time, time)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        mixed = weights @ v                                                # (batch, heads, time, d_head)
        merged = mixed.transpose(1, 2).reshape(batch, time, d_model)       # heads side by side again
        output = self.out(merged)
        return (output, weights) if return_weights else output


# --- The memory task from lesson 4.9, with attention -------------------------------------------------

class AttentionClassifier(nn.Module):
    """Embed tokens, optionally add position information, apply one
    self-attention layer, classify from the final position."""

    def __init__(self, vocabulary: int, max_length: int, d_model: int = 32, n_heads: int = 2,
                 positions: bool = True) -> None:
        super().__init__()
        self.token = nn.Embedding(vocabulary, d_model)
        self.position = nn.Embedding(max_length, d_model) if positions else None
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.out = nn.Linear(d_model, vocabulary)

    def forward(self, tokens: torch.Tensor, return_weights: bool = False):
        x = self.token(tokens)
        if self.position is not None:
            x = x + self.position(torch.arange(tokens.shape[1]))           # the same vector for a position in every sequence
        attended, weights = self.attention(x, return_weights=True)
        logits = self.out((x + attended)[:, -1])                           # residual, then read the last position
        return (logits, weights) if return_weights else logits


def train_remember_first(length: int, positions: bool = True, steps: int = 400, vocabulary: int = 4,
                         seed: int = 0) -> tuple[float, AttentionClassifier]:
    """The task from lesson 4.9: the label is the first token of a random sequence."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = AttentionClassifier(vocabulary, length, positions=positions)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        tokens = torch.randint(0, vocabulary, (64, length), generator=generator)
        loss = nn.functional.cross_entropy(model(tokens), tokens[:, 0])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    tokens = torch.randint(0, vocabulary, (1000, length), generator=generator)
    with torch.no_grad():
        accuracy = (model(tokens).argmax(dim=1) == tokens[:, 0]).float().mean().item()
    return accuracy, model


if __name__ == "__main__":
    # A tiny lookup: three stored items and one query.
    keys = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    values = np.array([[10.0], [20.0], [30.0]])
    query = np.array([[4.0, 0.0]])
    output, weights = attention(query, keys, values)
    print("weights:", np.round(weights[0], 3), " output:", np.round(output[0], 2))

    print("\ncausal mask for 4 positions:")
    print(causal_mask(4).astype(int))

    print("\nremember the first of 4 tokens (chance is 25%; the LSTM in lesson 4.9 failed at length 80)")
    print(f"{'length':>6} {'attention':>10} {'no positions':>13}")
    for length in (20, 80, 200):
        with_positions, model = train_remember_first(length)
        without, _ = train_remember_first(length, positions=False)
        print(f"{length:>6} {with_positions:>10.1%} {without:>13.1%}")

    tokens = torch.randint(0, 4, (1, 200), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        _, weights = model(tokens, return_weights=True)
    last = weights[0, :, -1]                                       # each head's weights for the final position
    print(f"\nweight the last position puts on position 0, per head: {[round(w, 3) for w in last[:, 0].tolist()]}")
    print(f"a uniform spread over 200 positions would be {1 / 200:.3f}")
