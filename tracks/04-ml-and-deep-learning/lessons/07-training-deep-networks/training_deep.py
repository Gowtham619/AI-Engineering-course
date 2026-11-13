"""Lesson 4.7: what makes deep networks trainable: initialization, normalization,
residual connections, and how to debug a run.

    uv run --group dl python tracks/04-ml-and-deep-learning/lessons/07-training-deep-networks/training_deep.py
"""
from __future__ import annotations

import math

import torch
from torch import nn


# --- Initialization ---------------------------------------------------------------------------

def init_std(scheme: str, fan_in: int) -> float:
    """Standard deviation of the initial weights for a layer with `fan_in` inputs."""
    if scheme == "small":
        return 0.01
    if scheme == "large":
        return 1.0
    if scheme == "xavier":                 # keeps the signal steady through tanh
        return math.sqrt(1 / fan_in)
    if scheme == "he":                     # keeps the signal steady through ReLU
        return math.sqrt(2 / fan_in)
    raise ValueError(scheme)


def activation_scale_by_layer(scheme: str, activation: str = "relu", depth: int = 20,
                              width: int = 256, seed: int = 0) -> list[float]:
    """Push random data through `depth` layers and record the standard
    deviation of the activations after each one."""
    generator = torch.Generator().manual_seed(seed)
    act = torch.relu if activation == "relu" else torch.tanh
    x = torch.randn(512, width, generator=generator)
    scales = []
    for _ in range(depth):
        w = torch.randn(width, width, generator=generator) * init_std(scheme, width)
        x = act(x @ w)
        scales.append(x.std().item())
    return scales


# --- Normalization, from scratch ----------------------------------------------------------------

def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Normalize each example across its own features: mean 0, std 1, then a
    learned scale and shift. Works the same for any batch size, which is why
    transformers use it."""
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps) * weight + bias


def batch_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, running_mean: torch.Tensor,
               running_var: torch.Tensor, training: bool, momentum: float = 0.1,
               eps: float = 1e-5) -> torch.Tensor:
    """Normalize each feature across the batch.

    In training it uses the batch's own statistics and updates running
    averages. In evaluation it uses the running averages, so one example's
    output does not depend on what else is in the batch.
    """
    if training:
        mean, var = x.mean(dim=0), x.var(dim=0, unbiased=False)
        with torch.no_grad():
            n = x.shape[0]
            running_mean.mul_(1 - momentum).add_(momentum * mean)
            running_var.mul_(1 - momentum).add_(momentum * var * n / (n - 1))
    else:
        mean, var = running_mean, running_var
    return (x - mean) / torch.sqrt(var + eps) * weight + bias


# --- Residual connections -------------------------------------------------------------------------

class Block(nn.Module):
    """One layer of a deep network: optional normalization, a linear layer, an
    activation, and optionally a skip connection that adds the input back."""

    def __init__(self, width: int, residual: bool, norm: bool) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width) if norm else nn.Identity()
        self.linear = nn.Linear(width, width)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.tanh(self.linear(self.norm(x)))
        return x + out if self.residual else out        # the skip: output = input + change


class DeepMLP(nn.Module):
    def __init__(self, n_in: int, width: int, depth: int, n_out: int, residual: bool = False,
                 norm: bool = False) -> None:
        super().__init__()
        self.first = nn.Linear(n_in, width)
        self.blocks = nn.ModuleList(Block(width, residual, norm) for _ in range(depth))
        self.last = nn.Linear(width, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.first(x))
        for block in self.blocks:
            x = block(x)
        return self.last(x)


# --- Debugging tools -------------------------------------------------------------------------------

def gradient_norm_by_block(model: DeepMLP, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    """The gradient norm of each block's weights after one backward pass,
    from the first block (furthest from the loss) to the last."""
    model.zero_grad()
    nn.functional.cross_entropy(model(x), y).backward()
    return [block.linear.weight.grad.norm().item() for block in model.blocks]


def overfit_one_batch(model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 300,
                      learning_rate: float = 1e-2) -> float:
    """Train on a single batch only. A correct model and loop should drive the
    loss close to zero. If they cannot, there is a bug."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss = torch.tensor(float("nan"))
    for _ in range(steps):
        loss = nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def clipped_step(model: nn.Module, optimizer: torch.optim.Optimizer, loss: torch.Tensor,
                 max_norm: float) -> float:
    """A training step with gradient clipping. Returns the gradient norm before clipping."""
    optimizer.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    return float(norm)


def expected_initial_loss(n_classes: int) -> float:
    """A classifier that knows nothing should predict uniformly: loss = ln(classes)."""
    return math.log(n_classes)


if __name__ == "__main__":
    print("standard deviation of activations after layers 1, 5, 10 and 20 (ReLU, width 256)")
    for scheme in ("small", "large", "xavier", "he"):
        s = activation_scale_by_layer(scheme)
        print(f"  {scheme:7} {s[0]:10.3g} {s[4]:10.3g} {s[9]:10.3g} {s[19]:10.3g}")

    torch.manual_seed(0)
    x, y = torch.randn(64, 20), torch.randint(0, 5, (64,))
    print("\ngradient norm at the first and last of 30 blocks (tanh)")
    for name, kwargs in [("plain", {}), ("residual", {"residual": True}),
                         ("residual + layer norm", {"residual": True, "norm": True})]:
        torch.manual_seed(1)
        norms = gradient_norm_by_block(DeepMLP(20, 64, 30, 5, **kwargs), x, y)
        print(f"  {name:22} first {norms[0]:.2e}   last {norms[-1]:.2e}   ratio {norms[0] / norms[-1]:.2g}")

    print("\nloss after 300 steps on one batch of 64 (a 30-block network)")
    for name, kwargs in [("plain", {}), ("residual + layer norm", {"residual": True, "norm": True})]:
        torch.manual_seed(1)
        print(f"  {name:22} {overfit_one_batch(DeepMLP(20, 64, 30, 5, **kwargs), x, y):.4f}")
