import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from conv_nets_solutions import (ResidualConvBlock, conv1d, conv_parameters, receptive_field,  # noqa: E402
                                 shape_through)


def test_shape_through():
    layers = [("conv", 32, 3, 1, 1), ("pool", 0, 2, 2, 0), ("conv", 64, 3, 1, 1), ("pool", 0, 2, 2, 0)]
    assert shape_through(layers, channels=3, size=32) == [(32, 32, 32), (32, 16, 16), (64, 16, 16), (64, 8, 8)]
    # Check against real layers.
    net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.MaxPool2d(2))
    assert tuple(net(torch.zeros(1, 3, 32, 32)).shape[1:]) == (64, 8, 8)


def test_conv_parameters():
    assert conv_parameters(3, 64, 7) == 9472
    assert conv_parameters(3, 64, 7) == sum(p.numel() for p in nn.Conv2d(3, 64, 7).parameters())


def test_receptive_field():
    assert receptive_field([(3, 1)]) == 3
    assert receptive_field([(3, 1), (3, 1)]) == 5                 # two 3x3 layers see a 5x5 area
    assert receptive_field([(3, 1), (3, 1), (3, 1)]) == 7
    assert receptive_field([(3, 1), (2, 2), (3, 1)]) == 8         # pooling makes later layers see wider


def test_conv1d_matches_pytorch():
    torch.manual_seed(0)
    x, weight = torch.randn(2, 4, 10), torch.randn(6, 4, 3)
    assert torch.allclose(conv1d(x, weight), nn.functional.conv1d(x, weight), atol=1e-5)


def test_residual_conv_block():
    torch.manual_seed(0)
    block = ResidualConvBlock(8)
    x = torch.randn(4, 8, 6, 6)
    assert block(x).shape == x.shape                              # same shape, so the addition is possible
    for layer in (block.conv2, block.norm2):                      # silence the second branch entirely...
        for p in layer.parameters():
            nn.init.zeros_(p)
    block.eval()
    assert torch.allclose(block(x), torch.relu(x), atol=1e-5)     # ...and the block passes its input through
