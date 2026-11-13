"""Solutions to the coding exercises for lesson 4.6."""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

from pytorch_basics import evaluate, train_one_epoch


class ManualLinear(nn.Module):
    """Exercise 1: nn.Linear written out. nn.Parameter registers a tensor as trainable."""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * (2 / n_in) ** 0.5)
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T + self.bias


def manual_sgd_step(parameters, learning_rate: float) -> None:
    """Exercise 2: what optimizer.step() does for plain SGD."""
    with torch.no_grad():                    # the update itself must not be recorded
        for p in parameters:
            p -= learning_rate * p.grad      # in place: the tensor stays the same object


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Exercise 3: class probabilities for inference."""
    model.eval()
    return torch.softmax(model(x), dim=1)


def fit_with_early_stopping(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                            max_epochs: int, patience: int, learning_rate: float = 1e-3) -> int:
    """Exercise 4: stop when validation loss has not improved for `patience` epochs.

    Returns the number of epochs run. The model ends with its best weights.
    """
    device = torch.device("cpu")
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_loss, best_state, best_epoch = float("inf"), copy.deepcopy(model.state_dict()), 0
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, _ = evaluate(model, val_loader, loss_fn, device)
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return epoch


def gradient_norms(model: nn.Module) -> dict[str, float]:
    """Exercise 5: the size of each parameter's gradient after a backward pass."""
    return {name: p.grad.norm().item() for name, p in model.named_parameters() if p.grad is not None}
