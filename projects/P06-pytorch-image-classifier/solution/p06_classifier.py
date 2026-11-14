"""P06 reference solution: an image classifier with a full training pipeline.

    uv sync --group dl
    uv run --group dl python projects/P06-pytorch-image-classifier/solution/p06_classifier.py
    uv run --group dl python projects/P06-pytorch-image-classifier/solution/p06_classifier.py --dataset cifar10 --epochs 30

The default dataset is scikit-learn's bundled 8 x 8 digits, which needs no
download and trains in seconds. `--dataset cifar10` downloads CIFAR-10 (about
170 MB) through torchvision on first use.
"""
from __future__ import annotations

import argparse
import copy
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn


# --- Data ---------------------------------------------------------------------------------------

@dataclass
class Data:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    classes: list[str]
    flip: bool                      # is a left-right flip a label-preserving augmentation?


def load_digits_data(seed: int = 0) -> Data:
    from sklearn.datasets import load_digits

    raw = load_digits()
    x = torch.tensor(raw.images / 16.0, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(raw.target, dtype=torch.long)
    order = torch.tensor(np.random.default_rng(seed).permutation(len(x)))
    a, b = int(0.7 * len(x)), int(0.85 * len(x))
    return Data(x[order[:a]], y[order[:a]], x[order[a:b]], y[order[a:b]], x[order[b:]], y[order[b:]],
                [str(d) for d in range(10)], flip=False)      # a flipped 2 is not a 2


def load_cifar10_data(root: str = "data", seed: int = 0) -> Data:
    from torchvision.datasets import CIFAR10

    train, test = CIFAR10(root, train=True, download=True), CIFAR10(root, train=False, download=True)

    def to_tensor(dataset):
        x = torch.tensor(dataset.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0   # channels first
        return x, torch.tensor(dataset.targets, dtype=torch.long)

    x, y = to_tensor(train)
    x_test, y_test = to_tensor(test)
    order = torch.tensor(np.random.default_rng(seed).permutation(len(x)))
    return Data(x[order[:45_000]], y[order[:45_000]], x[order[45_000:]], y[order[45_000:]],
                x_test, y_test, list(train.classes), flip=True)


def normalize(data: Data) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean and standard deviation, from the training set only (lesson 4.1)."""
    mean = data.x_train.mean(dim=(0, 2, 3), keepdim=True)
    std = data.x_train.std(dim=(0, 2, 3), keepdim=True)
    for name in ("x_train", "x_val", "x_test"):
        setattr(data, name, (getattr(data, name) - mean) / std)
    return mean, std


def augment(x: torch.Tensor, flip: bool, generator: torch.Generator, max_shift: int = 1) -> torch.Tensor:
    """Random shifts of up to max_shift pixels and, where it preserves the label, random flips."""
    n, _, height, width = x.shape
    padded = nn.functional.pad(x, (max_shift,) * 4)
    dx = torch.randint(0, 2 * max_shift + 1, (n,), generator=generator)
    dy = torch.randint(0, 2 * max_shift + 1, (n,), generator=generator)
    out = torch.stack([padded[i, :, dy[i]:dy[i] + height, dx[i]:dx[i] + width] for i in range(n)])
    if flip:
        flipped = torch.rand(n, generator=generator) < 0.5
        out[flipped] = out[flipped].flip(dims=[-1])
    return out


# --- Model --------------------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)   # no bias: the norm has one
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.norm1(self.conv1(x)))
        return torch.relu(x + self.norm2(self.conv2(out)))


class SmallResNet(nn.Module):
    """Stages of residual blocks, each stage doubling the channels and halving
    the image, then global average pooling and a linear classifier. Works for
    any image size, because the pooling removes the spatial dimensions."""

    def __init__(self, in_channels: int, n_classes: int, width: int = 32, stages: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_channels, width, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(width), nn.ReLU(), ResidualBlock(width)]
        channels = width
        for _ in range(stages - 1):
            layers += [nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(channels * 2), nn.ReLU(), ResidualBlock(channels * 2)]
            channels *= 2
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)).flatten(1))


class LinearBaseline(nn.Module):
    """Softmax regression on raw pixels: the baseline to beat."""

    def __init__(self, n_inputs: int, n_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_inputs, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.flatten(1))


# --- Training -----------------------------------------------------------------------------------

def warmup_cosine(step: int, total_steps: int, warmup_steps: int) -> float:
    """Learning-rate multiplier: a linear rise, then half a cosine down to zero (lesson 3.8)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)])


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device) -> float:
    return (predict_logits(model, x, device).argmax(dim=1) == y).float().mean().item()


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    best_epoch: int = 0


def train(model: nn.Module, data: Data, epochs: int, device: torch.device, batch_size: int = 64,
          learning_rate: float = 3e-3, weight_decay: float = 1e-2, use_augmentation: bool = True,
          checkpoint: Path | None = None, seed: int = 0, start: dict | None = None,
          stop_after_epoch: int | None = None) -> History:
    """Train with AdamW, warm-up and cosine decay, augmentation, gradient
    clipping, and a checkpoint of the best validation accuracy.

    Pass `start`, a loaded checkpoint, to resume where a previous run stopped.
    `stop_after_epoch` ends the run early, as an interruption would.
    """
    generator = torch.Generator().manual_seed(seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(data.x_train) / batch_size)
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, total_steps, steps_per_epoch))
    history, best_accuracy, first_epoch = History(), -1.0, 0
    best_state = copy.deepcopy(model.state_dict())
    if start is not None:
        model.load_state_dict(start["model"])
        optimizer.load_state_dict(start["optimizer"])
        scheduler.load_state_dict(start["scheduler"])
        history, best_accuracy, first_epoch = start["history"], start["best_accuracy"], start["epoch"] + 1
        best_state = start["best_model"]
        generator.set_state(start["generator"])       # so shuffling and augmentation continue identically

    for epoch in range(first_epoch, epochs):
        model.train()
        order = torch.randperm(len(data.x_train), generator=generator)
        total = 0.0
        for i in range(0, len(order), batch_size):
            batch = order[i:i + batch_size]
            x = data.x_train[batch]
            if use_augmentation:
                x = augment(x, data.flip, generator)
            x, y = x.to(device), data.y_train[batch].to(device)
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch)
        history.train_loss.append(total / len(order))
        history.learning_rate.append(scheduler.get_last_lr()[0])
        history.val_accuracy.append(accuracy(model, data.x_val, data.y_val, device))
        if history.val_accuracy[-1] > best_accuracy:
            best_accuracy, history.best_epoch = history.val_accuracy[-1], epoch
            best_state = copy.deepcopy(model.state_dict())
        if checkpoint is not None:
            torch.save({"model": model.state_dict(), "best_model": best_state,
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "history": history, "best_accuracy": best_accuracy, "epoch": epoch,
                        "generator": generator.get_state()}, checkpoint)
        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            break
    model.load_state_dict(best_state)
    return history


# --- Error analysis -----------------------------------------------------------------------------

def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Entry (i, j): examples of true class i predicted as class j."""
    matrix = torch.zeros(n_classes, n_classes, dtype=torch.long)
    matrix.index_put_((y_true, y_pred), torch.ones_like(y_true), accumulate=True)
    return matrix


def per_class_accuracy(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.diag().float() / matrix.sum(dim=1).clamp(min=1)


def most_confused_pairs(matrix: torch.Tensor, classes: list[str], k: int = 3) -> list[tuple[str, str, int]]:
    """The k largest off-diagonal entries: (true class, predicted class, count)."""
    off_diagonal = matrix.clone()
    off_diagonal.fill_diagonal_(0)
    top = off_diagonal.flatten().topk(k)
    n = len(classes)
    return [(classes[i // n], classes[i % n], int(count)) for count, i in zip(top.values.tolist(), top.indices.tolist())
            if count > 0]


def worst_mistakes(logits: torch.Tensor, y_true: torch.Tensor, k: int = 5) -> list[dict]:
    """The misclassified examples the model was most confidently wrong about."""
    probabilities = torch.softmax(logits, dim=1)
    predicted = probabilities.argmax(dim=1)
    losses = nn.functional.cross_entropy(logits, y_true, reduction="none")
    wrong = (predicted != y_true).nonzero().flatten()
    ranked = wrong[losses[wrong].argsort(descending=True)][:k]
    return [{"index": int(i), "true": int(y_true[i]), "predicted": int(predicted[i]),
             "confidence": float(probabilities[i, predicted[i]]), "loss": float(losses[i])} for i in ranked]


# --- Command line ---------------------------------------------------------------------------------

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(dataset: str = "digits", epochs: int = 15, device: torch.device | None = None,
         checkpoint: Path | None = None, batch_size: int = 64) -> dict:
    torch.manual_seed(0)
    data = load_digits_data() if dataset == "digits" else load_cifar10_data()
    normalize(data)
    # A tiny model on tiny images is faster on the CPU than on a GPU.
    device = device or (torch.device("cpu") if dataset == "digits" else pick_device())
    channels, n_classes = data.x_train.shape[1], len(data.classes)
    print(f"{dataset}: {len(data.x_train):,} train / {len(data.x_val):,} val / {len(data.x_test):,} test, "
          f"images {tuple(data.x_train.shape[1:])}, device {device}")

    baseline = LinearBaseline(data.x_train[0].numel(), n_classes)
    # A baseline deserves a fair chance: its own, larger, learning rate and as many epochs.
    train(baseline, data, epochs, device, batch_size, learning_rate=2e-2, use_augmentation=False)
    baseline_accuracy = accuracy(baseline, data.x_test, data.y_test, device)

    model = SmallResNet(channels, n_classes, width=32 if dataset == "digits" else 64,
                        stages=2 if dataset == "digits" else 3)
    history = train(model, data, epochs, device, batch_size, checkpoint=checkpoint)
    for epoch in sorted({0, epochs // 4, epochs // 2, 3 * epochs // 4, epochs - 1}):
        print(f"  epoch {epoch + 1:>3}: train loss {history.train_loss[epoch]:.3f}, "
              f"val accuracy {history.val_accuracy[epoch]:.1%}")
    logits = predict_logits(model, data.x_test, device)
    test_accuracy = (logits.argmax(dim=1) == data.y_test).float().mean().item()
    matrix = confusion_matrix(data.y_test, logits.argmax(dim=1), n_classes)

    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"linear baseline test accuracy: {baseline_accuracy:.1%}")
    print(f"model test accuracy:           {test_accuracy:.1%} (best validation epoch: {history.best_epoch + 1} of {epochs})")
    worst_class = per_class_accuracy(matrix).argmin().item()
    print(f"weakest class: {data.classes[worst_class]} at {per_class_accuracy(matrix)[worst_class]:.1%}")
    print("most confused (true -> predicted, count):", most_confused_pairs(matrix, data.classes))
    for mistake in worst_mistakes(logits, data.y_test, k=3):
        print(f"  test image {mistake['index']}: true {data.classes[mistake['true']]}, predicted "
              f"{data.classes[mistake['predicted']]} with {mistake['confidence']:.0%} confidence")
    return {"baseline": baseline_accuracy, "test": test_accuracy, "history": history}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an image classifier.")
    parser.add_argument("--dataset", choices=["digits", "cifar10"], default="digits")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    main(args.dataset, args.epochs, checkpoint=args.checkpoint, batch_size=args.batch_size)
