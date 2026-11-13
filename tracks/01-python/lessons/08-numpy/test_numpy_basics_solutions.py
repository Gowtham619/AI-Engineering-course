import numpy as np

from numpy_basics_solutions import mean_pool, one_hot, pairwise_distances, standardize


def test_pairwise_distances():
    a = np.array([[0.0, 0.0], [3.0, 4.0]])
    b = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    distances = pairwise_distances(a, b)
    assert distances.shape == (2, 3)
    assert np.allclose(distances, [[0.0, 3.0, 4.0], [5.0, 4.0, 3.0]])


def test_one_hot():
    assert one_hot(np.array([2, 0, 1]), 3).tolist() == [[0, 0, 1], [1, 0, 0], [0, 1, 0]]


def test_standardize():
    x = np.array([[1.0, 10.0, 5.0], [2.0, 20.0, 5.0], [3.0, 30.0, 5.0]])
    z = standardize(x)
    assert np.allclose(z.mean(axis=0), 0)
    assert np.allclose(z[:, :2].std(axis=0), 1)
    assert np.allclose(z[:, 2], 0)  # constant column


def test_mean_pool_ignores_padding():
    embeddings = np.array([
        [[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]],   # third token is padding
        [[2.0, 4.0], [4.0, 6.0], [6.0, 8.0]],
    ])
    mask = np.array([[1, 1, 0], [1, 1, 1]])
    assert np.allclose(mean_pool(embeddings, mask), [[2.0, 2.0], [4.0, 6.0]])
