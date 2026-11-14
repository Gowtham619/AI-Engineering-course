"""P06 starter: an image classifier with a full training pipeline.

Copy this file into your own repository as p06_classifier.py and fill in the TODOs.
The brief is in ../README.md.

    uv sync --group dl
    uv run --group dl python p06_classifier.py
    uv run --group dl python p06_classifier.py --dataset cifar10 --epochs 30
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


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
    """1,797 handwritten digits, 8 x 8 pixels, bundled with scikit-learn. No download."""
    from sklearn.datasets import load_digits

    raw = load_digits()
    x = torch.tensor(raw.images / 16.0, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(raw.target, dtype=torch.long)
    order = torch.tensor(np.random.default_rng(seed).permutation(len(x)))
    a, b = int(0.7 * len(x)), int(0.85 * len(x))
    return Data(x[order[:a]], y[order[:a]], x[order[a:b]], y[order[a:b]], x[order[b:]], y[order[b:]],
                [str(d) for d in range(10)], flip=False)


def load_cifar10_data(root: str = "data", seed: int = 0) -> Data:
    """60,000 colour images, 32 x 32, in 10 classes. Downloads about 170 MB on first use."""
    from torchvision.datasets import CIFAR10

    train, test = CIFAR10(root, train=True, download=True), CIFAR10(root, train=False, download=True)

    def to_tensor(dataset):
        x = torch.tensor(dataset.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        return x, torch.tensor(dataset.targets, dtype=torch.long)

    x, y = to_tensor(train)
    x_test, y_test = to_tensor(test)
    order = torch.tensor(np.random.default_rng(seed).permutation(len(x)))
    return Data(x[order[:45_000]], y[order[:45_000]], x[order[45_000:]], y[order[45_000:]],
                x_test, y_test, list(train.classes), flip=True)


def normalize(data: Data) -> None:
    """TODO: standardize every split per channel. Whose statistics do you use?"""
    raise NotImplementedError


def augment(x: torch.Tensor, flip: bool, generator: torch.Generator) -> torch.Tensor:
    """TODO: random small shifts, and random left-right flips when `flip` is true."""
    raise NotImplementedError


# TODO: a baseline model (softmax regression on raw pixels) and your CNN.
#       The CNN must work for both 8 x 8 greyscale and 32 x 32 colour images.


def train(model: nn.Module, data: Data, epochs: int, device: torch.device,
          checkpoint: Path | None = None, start: dict | None = None):
    """TODO: the training loop. Requirements are in the brief: optimizer with
    weight decay, a learning-rate schedule, augmentation, validation after each
    epoch, a checkpoint that can resume, and the best weights restored at the end."""
    raise NotImplementedError


# TODO: confusion matrix, per-class accuracy, and the most confidently wrong predictions.


def main(dataset: str = "digits", epochs: int = 15) -> None:
    data = load_digits_data() if dataset == "digits" else load_cifar10_data()
    print(dataset, tuple(data.x_train.shape), data.classes)
    # TODO: normalize, train the baseline, train the model, report, analyse errors.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an image classifier.")
    parser.add_argument("--dataset", choices=["digits", "cifar10"], default="digits")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    main(args.dataset, args.epochs)
