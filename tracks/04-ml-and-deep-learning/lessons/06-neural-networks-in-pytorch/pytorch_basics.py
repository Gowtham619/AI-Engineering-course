"""Lesson 4.6: tensors, modules, data loaders and the training loop in PyTorch.

    uv sync --group dl
    uv run python tracks/04-ml-and-deep-learning/lessons/06-neural-networks-in-pytorch/pytorch_basics.py
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def pick_device() -> torch.device:
    """The fastest device available: an NVIDIA GPU, Apple Silicon's GPU, or the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Make weight initialization, shuffling and dropout repeatable."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    """A fully connected classifier. nn.Module tracks every parameter of every
    layer assigned as an attribute, so the optimizer can find them all."""

    def __init__(self, sizes: list[int], dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for n_in, n_out in zip(sizes[:-2], sizes[1:-1]):
            layers += [nn.Linear(n_in, n_out), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(sizes[-2], sizes[-1]))        # logits: no activation
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    """Wrap arrays in a Dataset and a DataLoader that yields mini-batches."""
    dataset = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    """One pass over the training data. Returns the mean loss per example."""
    model.train()                                    # dropout on
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)            # data must be on the model's device
        loss = loss_fn(model(x), y)                  # forward
        optimizer.zero_grad()                        # clear old gradients
        loss.backward()                              # backward
        optimizer.step()                             # update
        total += loss.item() * len(y)                # .item(): a plain number, not a graph node
    return total / len(loader.dataset)


@torch.no_grad()                                     # no graph is recorded inside
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
             device: torch.device) -> tuple[float, float]:
    """(mean loss, accuracy) on a dataset, without changing the model."""
    model.eval()                                     # dropout off
    total, correct = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
    return total / len(loader.dataset), correct / len(loader.dataset)


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, epochs: int,
        learning_rate: float = 1e-3, weight_decay: float = 0.0,
        device: torch.device | None = None) -> dict[str, list[float]]:
    """Train, evaluating after every epoch, and finish holding the weights from
    the epoch with the best validation loss."""
    device = device or torch.device("cpu")
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()                  # takes logits; applies log-softmax itself
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_loss, best_state = float("inf"), copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        history["train_loss"].append(train_one_epoch(model, train_loader, loss_fn, optimizer, device))
        val_loss, val_accuracy = evaluate(model, val_loader, loss_fn, device)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history


def save_checkpoint(model: nn.Module, path: Path, **extra) -> None:
    """Save the weights (the state dict), not the Python object."""
    torch.save({"model": model.state_dict(), **extra}, path)


def load_checkpoint(model: nn.Module, path: Path) -> dict:
    """Load weights into a model built with the same architecture."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return checkpoint


def load_digits_split(seed: int = 0):
    from sklearn.datasets import load_digits

    data = load_digits()
    x, y = data.data / 16.0, data.target
    order = np.random.default_rng(seed).permutation(len(x))
    a, b = int(0.7 * len(x)), int(0.85 * len(x))
    return (x[order[:a]], y[order[:a]]), (x[order[a:b]], y[order[a:b]]), (x[order[b:]], y[order[b:]])


if __name__ == "__main__":
    set_seed(0)
    device = pick_device()
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_digits_split()
    train_loader = make_loader(x_train, y_train, batch_size=32, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size=256, shuffle=False)
    test_loader = make_loader(x_test, y_test, batch_size=256, shuffle=False)

    model = MLP([64, 64, 32, 10], dropout=0.1)
    print(f"device: {device}; {count_parameters(model):,} parameters")
    history = fit(model, train_loader, val_loader, epochs=20, learning_rate=5e-3, device=device)
    for epoch in (0, 4, 9, 19):
        print(f"  epoch {epoch + 1:>2}: train loss {history['train_loss'][epoch]:.3f}, "
              f"val loss {history['val_loss'][epoch]:.3f}, val accuracy {history['val_accuracy'][epoch]:.1%}")
    _, test_accuracy = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    print(f"test accuracy: {test_accuracy:.1%}")
