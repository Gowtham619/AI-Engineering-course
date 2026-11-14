"""Lesson 5.2: the transformer block, one piece at a time.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/02-the-transformer-block/transformer_block.py

Every piece here is written out explicitly. src/aicourse/tinygpt.py holds the
compact version used by later lessons; the tests check that the two agree.
"""
from __future__ import annotations

import math

import torch
from torch import nn

# --- Position information ----------------------------------------------------------------------


def sinusoidal_positions(length: int, d_model: int) -> torch.Tensor:
    """Fixed position vectors made of sines and cosines at different frequencies: (length, d_model)."""
    position = torch.arange(length).unsqueeze(1)
    frequency = torch.exp(-math.log(10_000) * torch.arange(0, d_model, 2) / d_model)
    encoding = torch.zeros(length, d_model)
    encoding[:, 0::2] = torch.sin(position * frequency)
    encoding[:, 1::2] = torch.cos(position * frequency)
    return encoding


def rotary(x: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding (RoPE): rotate each pair of dimensions by an
    angle proportional to the token's position.

    x: (..., time, d) with d even. Applied to queries and keys, not added to
    the embeddings. After it, the dot product of a query and a key depends on
    how far apart they are, not on where they are.
    """
    time, d = x.shape[-2], x.shape[-1]
    frequency = torch.exp(-math.log(10_000) * torch.arange(0, d, 2) / d)       # one per pair of dimensions
    angle = torch.arange(time).unsqueeze(1) * frequency                        # (time, d / 2)
    cos, sin = torch.cos(angle), torch.sin(angle)
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.empty_like(x)
    rotated[..., 0::2] = even * cos - odd * sin                                # a 2-D rotation of each pair
    rotated[..., 1::2] = even * sin + odd * cos
    return rotated


# --- The two sublayers -----------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Lesson 4.11's multi-head attention, with the causal mask built in."""

    def __init__(self, d_model: int, n_head: int, use_rotary: bool = False) -> None:
        super().__init__()
        self.n_head, self.d_head, self.use_rotary = n_head, d_model // n_head, use_rotary
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        batch, time, d_model = x.shape
        split = lambda t: t.view(batch, time, self.n_head, self.d_head).transpose(1, 2)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        if self.use_rotary:
            q, k = rotary(q), rotary(k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)                  # (batch, heads, time, time)
        future = torch.triu(torch.ones(time, time, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))                         # no looking ahead
        weights = torch.softmax(scores, dim=-1)
        output = self.out((weights @ v).transpose(1, 2).reshape(batch, time, d_model))
        return (output, weights) if return_weights else output


class MLP(nn.Module):
    """Expand to four times the width, apply GELU, project back. Each position
    is processed on its own: no information moves between tokens here."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, 4 * d_model)
        self.down = nn.Linear(4 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(nn.functional.gelu(self.up(x)))


# --- The block --------------------------------------------------------------------------------------

class Block(nn.Module):
    """A transformer block.

    pre_norm=True (modern):   x = x + sublayer(norm(x))
    pre_norm=False (original): x = norm(x + sublayer(x))
    """

    def __init__(self, d_model: int, n_head: int, pre_norm: bool = True, use_rotary: bool = False) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_head, use_rotary)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm:
            x = x + self.attention(self.norm1(x))      # read from the stream, write a change back
            x = x + self.mlp(self.norm2(x))
        else:
            x = self.norm1(x + self.attention(x))
            x = self.norm2(x + self.mlp(x))
        return x


def block_parameters(d_model: int) -> dict[str, int]:
    """Where a block's parameters are, by formula."""
    attention = 4 * (d_model * d_model + d_model)                     # query, key, value, output projections
    mlp = (d_model * 4 * d_model + 4 * d_model) + (4 * d_model * d_model + d_model)
    norms = 2 * 2 * d_model                                           # two layer norms: a scale and a shift each
    return {"attention": attention, "mlp": mlp, "norms": norms, "total": attention + mlp + norms}


def silence(block: Block) -> None:
    """Zero the output layer of both sublayers, so each contributes nothing."""
    for layer in (block.attention.out, block.mlp.down):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)


if __name__ == "__main__":
    counts = block_parameters(768)
    print("one block at d_model = 768:")
    for name, value in counts.items():
        print(f"  {name:10} {value:>10,}  ({value / counts['total']:.0%})")

    torch.manual_seed(0)
    q, k = torch.randn(1, 16, 8), torch.randn(1, 16, 8)
    q, k = q[:, :1].expand(1, 16, 8), k[:, :1].expand(1, 16, 8)      # the same content at every position
    scores = rotary(q) @ rotary(k).transpose(-2, -1)
    print("\nRoPE: score between positions (2, 5), (7, 10) and (11, 14), all 3 apart:")
    print("  ", [round(scores[0, i, i + 3].item(), 4) for i in (2, 7, 11)])

    x = torch.randn(1, 4, 32)
    print("\na block whose sublayers output zero:")
    for name, pre_norm in (("pre-norm", True), ("post-norm", False)):
        block = Block(32, 4, pre_norm)
        silence(block)
        print(f"   {name:9} changes its input by {(block(x) - x).abs().max().item():.3f}")
