"""Solutions to the coding exercises for lesson 4.7."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exercise 1: RMSNorm, the normalization used in most current LLMs.

    Layer norm without subtracting the mean and without a bias: divide each
    example by the root-mean-square of its features, then apply a learned scale.
    """
    rms = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + eps)
    return x / rms * weight


def apply_init(model: nn.Module, scheme: str) -> None:
    """Exercise 2: re-initialize every linear layer's weights and zero its biases."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            fan_in = module.weight.shape[1]
            std = {"he": math.sqrt(2 / fan_in), "xavier": math.sqrt(1 / fan_in),
                   "small": 0.01, "large": 1.0}[scheme]
            nn.init.normal_(module.weight, mean=0.0, std=std)
            nn.init.zeros_(module.bias)


def dead_relu_fraction(activations: torch.Tensor) -> float:
    """Exercise 3: the share of units that output zero for every example in the batch.

    activations: (batch, units), taken after a ReLU.
    """
    return (activations == 0).all(dim=0).float().mean().item()


def lr_range_test(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                  learning_rates: list[float], steps: int = 20) -> dict[float, float]:
    """Exercise 4: the loss reached after a few steps at each learning rate,
    always starting from the same initial weights."""
    start = copy.deepcopy(model.state_dict())
    results = {}
    for lr in learning_rates:
        model.load_state_dict(start)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        loss = torch.tensor(float("nan"))
        for _ in range(steps):
            loss = nn.functional.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        results[lr] = loss.item() if torch.isfinite(loss) else float("inf")
    model.load_state_dict(start)
    return results


def diagnose_curve(train_losses: list[float], val_losses: list[float], n_classes: int) -> str:
    """Exercise 5: a first reading of a pair of loss curves."""
    chance = math.log(n_classes)
    if any(not math.isfinite(v) for v in train_losses):
        return "diverged"
    if train_losses[-1] > 0.9 * chance:
        return "not learning"
    if val_losses[-1] > 1.2 * min(val_losses) and train_losses[-1] < train_losses[len(train_losses) // 2]:
        return "overfitting"
    return "healthy"
