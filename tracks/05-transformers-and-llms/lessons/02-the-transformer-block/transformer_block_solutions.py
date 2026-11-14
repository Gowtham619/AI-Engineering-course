"""Solutions to the coding exercises for lesson 5.2."""
from __future__ import annotations

import torch
from torch import nn

from transformer_block import Block, block_parameters


def model_parameters(vocab_size: int, context: int, d_model: int, n_layer: int,
                     tied: bool = True) -> dict[str, int]:
    """Exercise 1: parameters of a GPT-2-style model with learned positions."""
    counts = {
        "token_embedding": vocab_size * d_model,
        "position_embedding": context * d_model,
        "blocks": n_layer * block_parameters(d_model)["total"],
        "final_norm": 2 * d_model,
        "output_head": 0 if tied else vocab_size * d_model,      # tied: shares the embedding matrix
    }
    counts["total"] = sum(counts.values())
    return counts


class SwiGLU(nn.Module):
    """Exercise 2: the gated feed-forward layer used in many current models.

    One projection is passed through SiLU and multiplied by another: a learned
    gate. The hidden width is set to two thirds of 4 * d_model so that the
    parameter count matches the plain MLP.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        hidden = int(2 * 4 * d_model / 3)
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


class ModernBlock(Block):
    """Exercise 3: a block in the style of current open models: RMSNorm, rotary
    positions, a SwiGLU feed-forward layer, pre-norm."""

    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__(d_model, n_head, pre_norm=True, use_rotary=True)
        self.norm1, self.norm2 = nn.RMSNorm(d_model), nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model)


@torch.no_grad()
def write_sizes(block: Block, x: torch.Tensor) -> dict[str, float]:
    """Exercise 4: how large each sublayer's contribution is, relative to the stream it adds to."""
    attention = block.attention(block.norm1(x))
    after_attention = x + attention
    mlp = block.mlp(block.norm2(after_attention))
    return {"attention": (attention.norm() / x.norm()).item(),
            "mlp": (mlp.norm() / after_attention.norm()).item()}
