import numpy as np
import pytest

from decompositions import PCA, lora_update, low_rank_approximation, power_iteration, reconstruction_error


def test_eigenvector_is_only_scaled_by_its_matrix():
    matrix = np.array([[2.0, 0.0], [0.0, 0.5]])
    value, vector = power_iteration(matrix)
    assert value == pytest.approx(2.0)
    assert np.allclose(np.abs(vector), [1.0, 0.0], atol=1e-6)
    assert np.allclose(matrix @ vector, value * vector)


def test_power_iteration_matches_numpy_on_a_symmetric_matrix():
    rng = np.random.default_rng(1)
    m = rng.normal(size=(5, 5))
    symmetric = m @ m.T
    value, vector = power_iteration(symmetric, steps=2000)
    assert value == pytest.approx(np.linalg.eigvalsh(symmetric)[-1])
    assert np.allclose(symmetric @ vector, value * vector, atol=1e-6)


def test_svd_reconstructs_and_truncation_error_is_the_dropped_singular_values():
    rng = np.random.default_rng(2)
    matrix = rng.normal(size=(8, 6))
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    assert np.allclose(low_rank_approximation(matrix, 6), matrix)
    for k in (1, 3, 5):
        approximation = low_rank_approximation(matrix, k)
        assert np.linalg.matrix_rank(approximation) == k
        expected = np.sqrt((singular_values[k:] ** 2).sum())   # Eckart-Young theorem
        assert reconstruction_error(matrix, approximation) == pytest.approx(expected)


def test_a_rank_one_matrix_is_captured_by_one_component():
    column, row = np.array([[1.0], [2.0], [3.0]]), np.array([[4.0, 5.0]])
    matrix = column @ row            # every row is a multiple of [4, 5]
    assert np.linalg.matrix_rank(matrix) == 1
    assert np.allclose(low_rank_approximation(matrix, 1), matrix)


@pytest.fixture
def stretched_data():
    """Points spread widely along the diagonal y = x and narrowly across it."""
    rng = np.random.default_rng(3)
    along, across = rng.normal(scale=3.0, size=500), rng.normal(scale=0.3, size=500)
    return np.column_stack([along - across, along + across]) / np.sqrt(2) + [10.0, -5.0]


def test_pca_finds_the_direction_of_greatest_spread(stretched_data):
    pca = PCA(n_components=2).fit(stretched_data)
    first = pca.components_[0]
    assert np.allclose(np.abs(first), [0.7071, 0.7071], atol=0.02)       # the diagonal
    assert abs(pca.components_[0] @ pca.components_[1]) < 1e-12          # directions are perpendicular
    assert pca.explained_variance_ratio_[0] > 0.98
    assert pca.explained_variance_ratio_.sum() == pytest.approx(1.0)
    assert np.allclose(pca.mean_, [10.0, -5.0], atol=0.3)


def test_pca_transform_and_inverse(stretched_data):
    full = PCA(n_components=2).fit(stretched_data)
    assert np.allclose(full.inverse_transform(full.transform(stretched_data)), stretched_data)

    one = PCA(n_components=1)
    z = one.fit_transform(stretched_data)
    assert z.shape == (500, 1)
    assert np.var(z[:, 0], ddof=1) == pytest.approx(one.explained_variance_[0])
    restored = one.inverse_transform(z)
    relative_error = np.linalg.norm(stretched_data - restored) / np.linalg.norm(
        stretched_data - stretched_data.mean(axis=0))
    assert relative_error < 0.15      # one number per point keeps almost everything


def test_lora_update_is_low_rank_and_small():
    rng = np.random.default_rng(4)
    weight = rng.normal(size=(64, 64))
    b, a = rng.normal(size=(64, 4)), rng.normal(size=(4, 64))
    updated = lora_update(weight, a, b)
    assert updated.shape == weight.shape
    assert np.linalg.matrix_rank(updated - weight) == 4
    assert a.size + b.size == 512 and weight.size == 4096    # 8x fewer numbers to learn
