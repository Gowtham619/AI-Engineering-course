"""P04 reference solution: PCA and three optimizers from scratch, with plots.

    uv run python projects/P04-pca-and-optimizer-visualizer/solution/p04_visualize.py

Writes four PNG files to ./p04_output:

    pca_projection.png        handwritten digits projected onto two components
    explained_variance.png    how much variance each component keeps
    reconstructions.png       digits rebuilt from 2, 8, 16 and 32 components
    optimizer_paths.png       gradient descent, momentum and Adam on two surfaces
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

Gradient = Callable[[np.ndarray], np.ndarray]


# --- PCA --------------------------------------------------------------------------------

class PCA:
    def __init__(self, n_components: int) -> None:
        self.n_components = n_components

    def fit(self, x: np.ndarray) -> PCA:
        self.mean_ = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - self.mean_, full_matrices=False)
        variance = s ** 2 / (len(x) - 1)
        self.components_ = vt[:self.n_components]
        self.explained_variance_ = variance[:self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / variance.sum()
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) @ self.components_.T

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return z @ self.components_ + self.mean_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


# --- Optimizers -----------------------------------------------------------------------------

class GradientDescent:
    name = "gradient descent"

    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        return x - self.learning_rate * grad


class Momentum:
    name = "momentum"

    def __init__(self, learning_rate: float, beta: float = 0.9) -> None:
        self.learning_rate, self.beta = learning_rate, beta
        self.velocity: np.ndarray | None = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self.velocity = grad if self.velocity is None else self.beta * self.velocity + grad
        return x - self.learning_rate * self.velocity


class Adam:
    name = "Adam"

    def __init__(self, learning_rate: float, beta1: float = 0.9, beta2: float = 0.999,
                 epsilon: float = 1e-8) -> None:
        self.learning_rate, self.beta1, self.beta2, self.epsilon = learning_rate, beta1, beta2, epsilon
        self.m: np.ndarray | None = None
        self.v: np.ndarray | None = None
        self.t = 0

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m, self.v = np.zeros_like(x), np.zeros_like(x)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return x - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


def minimize(grad_fn: Gradient, start: np.ndarray, optimizer, steps: int) -> np.ndarray:
    x = np.asarray(start, dtype=float)
    path = [x]
    for _ in range(steps):
        x = optimizer.step(x, grad_fn(x))
        path.append(x)
    return np.array(path)


# --- Surfaces. Each takes arrays x and y so it can be evaluated on a whole grid. --------------

def bowl(x, y):
    return 0.5 * (x ** 2 + 25 * y ** 2)


def bowl_gradient(p: np.ndarray) -> np.ndarray:
    return np.array([p[0], 25 * p[1]])


def rosenbrock(x, y):
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2


def rosenbrock_gradient(p: np.ndarray) -> np.ndarray:
    return np.array([-2 * (1 - p[0]) - 400 * p[0] * (p[1] - p[0] ** 2),
                     200 * (p[1] - p[0] ** 2)])


# --- Plots ----------------------------------------------------------------------------------

def plot_pca_projection(x: np.ndarray, labels: np.ndarray, path: Path) -> PCA:
    pca = PCA(2)
    z = pca.fit_transform(x)
    fig, ax = plt.subplots(figsize=(7, 6))
    points = ax.scatter(z[:, 0], z[:, 1], c=labels, cmap="tab10", s=8, alpha=0.8)
    ax.legend(*points.legend_elements(), title="Digit", loc="center left", bbox_to_anchor=(1, 0.5))
    share = pca.explained_variance_ratio_
    ax.set_xlabel(f"Component 1 ({share[0]:.0%} of variance)")
    ax.set_ylabel(f"Component 2 ({share[1]:.0%} of variance)")
    ax.set_title("64-dimensional digit images projected onto 2 components")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return pca


def plot_explained_variance(x: np.ndarray, path: Path) -> np.ndarray:
    ratios = PCA(x.shape[1]).fit(x).explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(1, len(ratios) + 1), ratios, label="Each component")
    ax.plot(range(1, len(ratios) + 1), cumulative, color="black", label="Cumulative")
    needed = int(np.searchsorted(cumulative, 0.9) + 1)
    ax.axvline(needed, linestyle="--", color="gray")
    ax.annotate(f"{needed} components keep 90%", (needed, 0.5), textcoords="offset points",
                xytext=(6, 0))
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Share of variance")
    ax.set_title("Explained variance")
    ax.legend(loc="center right")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return cumulative


def plot_reconstructions(x: np.ndarray, path: Path, ks: tuple[int, ...] = (2, 8, 16, 32),
                         n_images: int = 6) -> dict[int, float]:
    """Rebuild a few digits from k components each. Returns the mean squared error per k."""
    fig, axes = plt.subplots(len(ks) + 1, n_images, figsize=(n_images * 1.2, (len(ks) + 1) * 1.3))
    errors = {}
    rows = [("original", x[:n_images])]
    for k in ks:
        pca = PCA(k).fit(x)
        restored = pca.inverse_transform(pca.transform(x))
        errors[k] = float(np.mean((x - restored) ** 2))
        rows.append((f"k = {k}", restored[:n_images]))
    for row, (label, images) in zip(axes, rows):
        for ax, image in zip(row, images):
            ax.imshow(image.reshape(8, 8), cmap="gray_r")
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(label, rotation=0, ha="right", va="center")
    fig.suptitle("Digits rebuilt from k principal components")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return errors


SURFACES = [
    # title, function, gradient, start, minimum, steps, x range, y range, optimizers
    ("Stretched bowl", bowl, bowl_gradient, np.array([-9.0, 1.5]), (0.0, 0.0), 60, (-10, 2), (-2, 2),
     lambda: [GradientDescent(0.07), Momentum(0.03, beta=0.7), Adam(0.3)]),
    ("Rosenbrock valley", rosenbrock, rosenbrock_gradient, np.array([-1.0, 1.0]), (1.0, 1.0), 2000,
     (-1.5, 1.5), (-0.5, 1.5),
     lambda: [GradientDescent(0.001), Momentum(0.0005), Adam(0.02)]),
]


def plot_optimizer_paths(path: Path) -> dict[str, dict[str, float]]:
    """Contours of each surface with every optimizer's route. Returns final values."""
    fig, axes = plt.subplots(1, len(SURFACES), figsize=(13, 5))
    final: dict[str, dict[str, float]] = {}
    for ax, (title, fn, grad, start, minimum, steps, xr, yr, make_optimizers) in zip(axes, SURFACES):
        xs, ys = np.meshgrid(np.linspace(*xr, 200), np.linspace(*yr, 200))
        ax.contour(xs, ys, fn(xs, ys), levels=np.logspace(-1, 3.5, 14), colors="0.7", linewidths=0.7)
        final[title] = {}
        for optimizer in make_optimizers():
            route = minimize(grad, start, optimizer, steps)
            visible = np.clip(route, [xr[0], yr[0]], [xr[1], yr[1]])
            value = float(fn(*route[-1]))
            line, = ax.plot(visible[:, 0], visible[:, 1], linewidth=1,
                            label=f"{optimizer.name}, lr {optimizer.learning_rate}: ends at f = {value:.0e}")
            # A large marker where each optimizer stopped, since routes can overlap.
            ax.plot(*visible[-1], marker="X", markersize=9, color=line.get_color(),
                    markeredgecolor="black")
            final[title][optimizer.name] = value
        ax.plot(*start, "ko", label="start")
        ax.plot(*minimum, marker="*", markersize=14, color="gold", markeredgecolor="black",
                linestyle="none", label="minimum")
        ax.set_title(f"{title}, {steps} steps")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(fontsize=8, loc="lower left")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return final


def main(out_dir: Path = Path("p04_output")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    digits = load_digits()
    pca = plot_pca_projection(digits.data, digits.target, out_dir / "pca_projection.png")
    cumulative = plot_explained_variance(digits.data, out_dir / "explained_variance.png")
    errors = plot_reconstructions(digits.data, out_dir / "reconstructions.png")
    final = plot_optimizer_paths(out_dir / "optimizer_paths.png")

    print(f"2 components keep {pca.explained_variance_ratio_.sum():.1%} of the variance")
    print(f"{int(np.searchsorted(cumulative, 0.9) + 1)} of 64 components keep 90%")
    print("reconstruction error:", {k: round(v, 2) for k, v in errors.items()})
    for surface, values in final.items():
        print(surface + ":", {name: f"{value:.1e}" for name, value in values.items()})
    print(f"plots written to {out_dir}/")


if __name__ == "__main__":
    main()
