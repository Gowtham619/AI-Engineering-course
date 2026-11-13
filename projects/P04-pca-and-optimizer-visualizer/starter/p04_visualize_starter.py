"""P04 starter: PCA and three optimizers from scratch, with plots.

Copy this file into your own repository as p04_visualize.py and fill in the TODOs.
The brief is in ../README.md.

    uv run python p04_visualize.py
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no display needed
import matplotlib.pyplot as plt  # noqa: F401  (you will use it)
import numpy as np
from sklearn.datasets import load_digits

Gradient = Callable[[np.ndarray], np.ndarray]


class PCA:
    """TODO: fit, transform, inverse_transform and fit_transform, using np.linalg.svd.

    After fit, expose mean_, components_, explained_variance_ and
    explained_variance_ratio_, with the same meaning as scikit-learn's.
    Do not use sklearn.decomposition here; your tests compare against it.
    """

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components


class GradientDescent:
    name = "gradient descent"

    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """TODO"""
        raise NotImplementedError


# TODO: Momentum and Adam, with the same step(x, grad) interface.


def minimize(grad_fn: Gradient, start: np.ndarray, optimizer, steps: int) -> np.ndarray:
    """TODO: run the optimizer and return every point visited, shape (steps + 1, dim)."""
    raise NotImplementedError


# TODO: two surfaces and their gradients. The lesson's stretched bowl and the
# Rosenbrock function are good choices. Check each gradient numerically.


def plot_pca_projection(x: np.ndarray, labels: np.ndarray, path: Path) -> PCA:
    """TODO: scatter the data on its first two components, coloured by label."""
    raise NotImplementedError


def plot_explained_variance(x: np.ndarray, path: Path) -> np.ndarray:
    """TODO: per-component and cumulative explained variance. Return the cumulative values."""
    raise NotImplementedError


def plot_reconstructions(x: np.ndarray, path: Path) -> dict[int, float]:
    """TODO: a few images rebuilt from different numbers of components.
    Return the mean squared error for each number."""
    raise NotImplementedError


def plot_optimizer_paths(path: Path) -> dict[str, dict[str, float]]:
    """TODO: contours of each surface with each optimizer's route drawn on top."""
    raise NotImplementedError


def main(out_dir: Path = Path("p04_output")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    digits = load_digits()   # 1,797 images of handwritten digits, 8 x 8 pixels each
    # TODO: make the four plots and print the headline numbers.
    print(digits.data.shape, digits.target[:10])


if __name__ == "__main__":
    main()
