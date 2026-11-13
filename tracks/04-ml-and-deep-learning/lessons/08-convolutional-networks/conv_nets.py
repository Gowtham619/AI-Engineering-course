"""Lesson 4.8: convolution and pooling from scratch, and a small CNN.

    uv run --group dl python tracks/04-ml-and-deep-learning/lessons/08-convolutional-networks/conv_nets.py
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def output_size(size: int, kernel: int, stride: int = 1, padding: int = 0) -> int:
    """Height or width after a convolution or pooling layer."""
    return (size + 2 * padding - kernel) // stride + 1


def conv2d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
           stride: int = 1, padding: int = 0) -> torch.Tensor:
    """Convolution written out as loops.

    x: (batch, in_channels, height, width).
    weight: (out_channels, in_channels, kernel_h, kernel_w), one small filter per output channel.

    Slide each filter over the image. At every position, multiply the filter
    by the patch under it, element by element, and add everything up: a dot
    product between the filter and the patch.
    """
    if padding:
        x = nn.functional.pad(x, (padding, padding, padding, padding))     # zeros around the border
    batch, _, height, width = x.shape
    out_channels, _, kh, kw = weight.shape
    out_h, out_w = (height - kh) // stride + 1, (width - kw) // stride + 1
    out = torch.zeros(batch, out_channels, out_h, out_w, dtype=x.dtype)
    for i in range(out_h):
        for j in range(out_w):
            patch = x[:, :, i * stride:i * stride + kh, j * stride:j * stride + kw]   # (batch, in, kh, kw)
            # For every example and every filter: sum over channel and both kernel axes.
            out[:, :, i, j] = torch.einsum("bchw,ochw->bo", patch, weight)
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    return out


def max_pool2d(x: torch.Tensor, kernel: int) -> torch.Tensor:
    """Keep the largest value in each kernel x kernel block. Shrinks height and
    width by the kernel size and makes the result tolerant of small shifts."""
    batch, channels, height, width = x.shape
    blocks = x[:, :, :height // kernel * kernel, :width // kernel * kernel]
    blocks = blocks.reshape(batch, channels, height // kernel, kernel, width // kernel, kernel)
    return blocks.amax(dim=(3, 5))


VERTICAL_EDGE = torch.tensor([[[[-1.0, 0.0, 1.0],
                                [-1.0, 0.0, 1.0],
                                [-1.0, 0.0, 1.0]]]])     # responds where brightness rises left to right


class SmallCNN(nn.Module):
    """Two convolution layers and a classifier, for 8 x 8 images.

    global_pool=False: shrink to a 4 x 4 grid, flatten it, and classify. The
    classifier still knows where in the grid each feature was.
    global_pool=True: average each feature map over the whole image first, so
    the classifier sees only *whether* a feature occurred, not where.
    """

    def __init__(self, n_classes: int = 10, global_pool: bool = False) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),      # (1, 8, 8)  -> (16, 8, 8)
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),     # (16, 8, 8) -> (32, 8, 8)
        )
        if global_pool:
            self.pool = nn.AdaptiveAvgPool2d(1)                         # (32, 8, 8) -> (32, 1, 1)
            self.classifier = nn.Linear(32, n_classes)
        else:
            self.pool = nn.MaxPool2d(2)                                 # (32, 8, 8) -> (32, 4, 4)
            self.classifier = nn.Linear(32 * 4 * 4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)).flatten(start_dim=1))


class FlatMLP(nn.Module):
    """A fully connected network on the same images, for comparison."""

    def __init__(self, hidden: int = 128, n_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_digit_images(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Digits as images: (n, 1, 8, 8) float tensors with values 0 to 1."""
    from sklearn.datasets import load_digits

    data = load_digits()
    x = torch.tensor(data.images / 16.0, dtype=torch.float32).unsqueeze(1)    # add the channel axis
    y = torch.tensor(data.target, dtype=torch.long)
    order = torch.tensor(np.random.default_rng(seed).permutation(len(x)))
    cut = int(0.8 * len(x))
    return x[order[:cut]], y[order[:cut]], x[order[cut:]], y[order[cut:]]


def train_classifier(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 15,
                     batch_size: int = 32, learning_rate: float = 2e-3, seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return (model(x).argmax(dim=1) == y).float().mean().item()


def shift_right(x: torch.Tensor, pixels: int = 1) -> torch.Tensor:
    """Move every image right, filling the gap on the left with zeros."""
    shifted = torch.zeros_like(x)
    shifted[..., pixels:] = x[..., :-pixels]
    return shifted


def shift_left(x: torch.Tensor, pixels: int = 1) -> torch.Tensor:
    shifted = torch.zeros_like(x)
    shifted[..., :-pixels] = x[..., pixels:]
    return shifted


def augment_with_shifts(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Data augmentation: add a copy of every image moved one pixel left and one
    moved right. The label does not change, and the model learns that position
    does not matter."""
    return torch.cat([x, shift_left(x), shift_right(x)]), y.repeat(3)


if __name__ == "__main__":
    image = torch.zeros(1, 1, 5, 6)
    image[..., 3:] = 1.0                       # dark on the left, bright on the right
    print("image row:           ", image[0, 0, 0].tolist())
    print("vertical-edge filter:", conv2d(image, VERTICAL_EDGE)[0, 0, 0].tolist(), "\n")

    x_train, y_train, x_test, y_test = load_digit_images()
    shifted = shift_right(x_test)
    augmented = augment_with_shifts(x_train, y_train)
    print(f"{'model':32} {'parameters':>10} {'test accuracy':>14} {'shifted 1 pixel':>16}")
    runs = [
        ("MLP", FlatMLP, (x_train, y_train), 15),
        ("CNN", SmallCNN, (x_train, y_train), 15),
        ("CNN, global pooling", lambda: SmallCNN(global_pool=True), (x_train, y_train), 60),
        ("MLP, trained on shifted copies", FlatMLP, augmented, 8),
        ("CNN, trained on shifted copies", SmallCNN, augmented, 8),
    ]
    for name, make, (x, y), epochs in runs:
        torch.manual_seed(0)
        model = make()
        train_classifier(model, x, y, epochs=epochs)
        print(f"{name:32} {count_parameters(model):>10,} {accuracy(model, x_test, y_test):>14.1%} "
              f"{accuracy(model, shifted, y_test):>16.1%}")
