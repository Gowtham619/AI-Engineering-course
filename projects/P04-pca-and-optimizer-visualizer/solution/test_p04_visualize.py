import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA as SklearnPCA

from p04_visualize import (PCA, Adam, GradientDescent, Momentum, bowl, bowl_gradient, main,
                           minimize, plot_explained_variance, plot_optimizer_paths,
                           plot_pca_projection, plot_reconstructions, rosenbrock,
                           rosenbrock_gradient)


@pytest.fixture(scope="module")
def digits():
    return load_digits()


def align_signs(ours: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """A principal direction and its negative are equally valid, so flip ours to match."""
    signs = np.sign((ours * theirs).sum(axis=1, keepdims=True))
    return ours * signs


# --- PCA against scikit-learn -----------------------------------------------------------------

@pytest.mark.parametrize("k", [2, 10, 30])
def test_pca_matches_scikit_learn(digits, k):
    ours = PCA(k).fit(digits.data)
    theirs = SklearnPCA(n_components=k, svd_solver="full").fit(digits.data)
    assert np.allclose(ours.mean_, theirs.mean_)
    assert np.allclose(ours.explained_variance_, theirs.explained_variance_)
    assert np.allclose(ours.explained_variance_ratio_, theirs.explained_variance_ratio_)
    assert np.allclose(align_signs(ours.components_, theirs.components_), theirs.components_,
                       atol=1e-8)


def test_pca_transform_and_reconstruction_match_scikit_learn(digits):
    ours = PCA(5).fit(digits.data)
    theirs = SklearnPCA(n_components=5, svd_solver="full").fit(digits.data)
    z_ours, z_theirs = ours.transform(digits.data), theirs.transform(digits.data)
    signs = np.sign((ours.components_ * theirs.components_).sum(axis=1))
    assert np.allclose(z_ours * signs, z_theirs, atol=1e-8)
    # The reconstruction does not depend on the sign convention at all.
    assert np.allclose(ours.inverse_transform(z_ours), theirs.inverse_transform(z_theirs), atol=1e-8)


def test_pca_components_are_orthonormal_and_ordered(digits):
    pca = PCA(20).fit(digits.data)
    assert np.allclose(pca.components_ @ pca.components_.T, np.eye(20), atol=1e-10)
    assert (np.diff(pca.explained_variance_) <= 1e-12).all()      # largest first
    assert PCA(64).fit(digits.data).explained_variance_ratio_.sum() == pytest.approx(1.0)


def test_more_components_reconstruct_better(digits):
    def error(k):
        pca = PCA(k).fit(digits.data)
        return np.mean((digits.data - pca.inverse_transform(pca.transform(digits.data))) ** 2)

    errors = [error(k) for k in (2, 8, 32, 64)]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 1e-20          # all 64 components: nothing is lost


# --- Optimizers -------------------------------------------------------------------------------

def test_all_three_optimizers_solve_the_bowl():
    start = np.array([-9.0, 1.5])
    for optimizer in (GradientDescent(0.07), Momentum(0.03, beta=0.7), Adam(0.3)):
        route = minimize(bowl_gradient, start, optimizer, 300)
        assert bowl(*route[-1]) < 1e-3, optimizer.name


def test_gradient_descent_diverges_past_the_stability_limit():
    route = minimize(bowl_gradient, np.array([-9.0, 1.5]), GradientDescent(0.09), 100)
    assert bowl(*route[-1]) > 1e6


def test_rosenbrock_separates_the_optimizers():
    start = np.array([-1.0, 1.0])
    values = {
        optimizer.name: rosenbrock(*minimize(rosenbrock_gradient, start, optimizer, 2000)[-1])
        for optimizer in (GradientDescent(0.001), Momentum(0.0005), Adam(0.02))
    }
    assert values["gradient descent"] > 0.01 > values["momentum"] > values["Adam"]


def test_hand_derived_gradients_match_numerical_ones():
    def numerical(fn, p, h=1e-6):
        return np.array([(fn(*(p + h * e)) - fn(*(p - h * e))) / (2 * h) for e in np.eye(2)])

    for point in (np.array([1.5, -0.5]), np.array([-1.0, 2.0])):
        assert np.allclose(bowl_gradient(point), numerical(bowl, point), atol=1e-5)
        assert np.allclose(rosenbrock_gradient(point), numerical(rosenbrock, point), atol=1e-4)


def test_minimize_records_every_point():
    route = minimize(bowl_gradient, np.array([1.0, 1.0]), GradientDescent(0.01), 10)
    assert route.shape == (11, 2) and route[0].tolist() == [1.0, 1.0]


# --- Plots ------------------------------------------------------------------------------------

def is_png(path) -> bool:
    return path.stat().st_size > 5_000 and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plots_are_written_and_return_their_numbers(digits, tmp_path):
    pca = plot_pca_projection(digits.data, digits.target, tmp_path / "projection.png")
    assert is_png(tmp_path / "projection.png")
    assert pca.explained_variance_ratio_.sum() == pytest.approx(0.285, abs=0.005)

    cumulative = plot_explained_variance(digits.data, tmp_path / "variance.png")
    assert is_png(tmp_path / "variance.png")
    assert int(np.searchsorted(cumulative, 0.9) + 1) == 21      # 21 of 64 components keep 90%

    errors = plot_reconstructions(digits.data, tmp_path / "reconstructions.png")
    assert is_png(tmp_path / "reconstructions.png")
    assert list(errors) == [2, 8, 16, 32] and errors[2] > errors[32]

    final = plot_optimizer_paths(tmp_path / "paths.png")
    assert is_png(tmp_path / "paths.png")
    assert set(final) == {"Stretched bowl", "Rosenbrock valley"}
    assert final["Rosenbrock valley"]["Adam"] < 1e-6


def test_main_writes_all_four_plots(tmp_path, capsys):
    main(tmp_path / "out")
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["explained_variance.png", "optimizer_paths.png", "pca_projection.png",
                     "reconstructions.png"]
    assert "21 of 64 components keep 90%" in capsys.readouterr().out
