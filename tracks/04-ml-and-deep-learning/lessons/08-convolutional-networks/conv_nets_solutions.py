"""Solutions to the coding exercises for lesson 4.8."""
from __future__ import annotations

import torch
from torch import nn

from conv_nets import output_size


def shape_through(layers: list[tuple[str, int, int, int, int]], channels: int, size: int) -> list[tuple[int, int, int]]:
    """Exercise 1: (channels, height, width) after each layer of a square-image network.

    Each layer is ("conv", out_channels, kernel, stride, padding) or
    ("pool", 0, kernel, stride, 0).
    """
    shapes = []
    for kind, out_channels, kernel, stride, padding in layers:
        size = output_size(size, kernel, stride, padding)
        if kind == "conv":
            channels = out_channels
        shapes.append((channels, size, size))
    return shapes


def conv_parameters(in_channels: int, out_channels: int, kernel: int) -> int:
    """Exercise 2: weights plus biases of a convolution layer."""
    return out_channels * in_channels * kernel * kernel + out_channels


def receptive_field(layers: list[tuple[int, int]]) -> int:
    """Exercise 3: how many input pixels, along one axis, influence one output unit.

    layers: (kernel, stride) for each layer in order. Each layer widens the
    field by (kernel - 1) times the product of the strides before it.
    """
    field, jump = 1, 1
    for kernel, stride in layers:
        field += (kernel - 1) * jump
        jump *= stride
    return field


def conv1d(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exercise 4: convolution over a sequence. x: (batch, channels, length).
    weight: (out_channels, channels, kernel)."""
    kernel = weight.shape[-1]
    length = x.shape[-1] - kernel + 1
    out = torch.zeros(x.shape[0], weight.shape[0], length, dtype=x.dtype)
    for i in range(length):
        out[:, :, i] = torch.einsum("bck,ock->bo", x[:, :, i:i + kernel], weight)
    return out


class ResidualConvBlock(nn.Module):
    """Exercise 5: the building block of ResNet: two convolutions with a skip connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return torch.relu(x + out)                 # add the input back before the final activation
