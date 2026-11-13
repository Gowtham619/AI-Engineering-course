import numpy as np
import pytest

from numpy_basics import (cosine_loop, cosine_similarity_matrix, normalize_rows, search,
                          softmax, top_k)


def test_normalize_rows():
    x = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]])
    result = normalize_rows(x)
    assert np.allclose(result, [[0.6, 0.8], [0.0, 0.0], [1.0, 0.0]])
    assert x[0, 0] == 3.0  # the input is not modified


def test_cosine_similarity_matrix_shape_and_values():
    a = np.array([[1.0, 0.0], [1.0, 1.0]])
    b = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0]])
    sims = cosine_similarity_matrix(a, b)
    assert sims.shape == (2, 3)
    assert np.allclose(sims[0], [1.0, 0.0, -1.0])          # same, perpendicular, opposite
    assert np.allclose(sims[1], [0.7071, 0.7071, -0.7071], atol=1e-4)


def test_matrix_version_agrees_with_the_loop():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(4, 8)), rng.normal(size=(5, 8))
    sims = cosine_similarity_matrix(a, b)
    for i in range(4):
        for j in range(5):
            assert sims[i, j] == pytest.approx(cosine_loop(a[i].tolist(), b[j].tolist()))


def test_top_k_returns_best_first():
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    assert top_k(scores, 2).tolist() == [1, 3]
    assert top_k(scores, 10).tolist() == [1, 3, 2, 0]   # k larger than the array
    assert top_k(scores, 0).tolist() == []


def test_softmax_sums_to_one_and_keeps_order():
    probs = softmax(np.array([1.0, 2.0, 3.0]))
    assert probs.sum() == pytest.approx(1.0)
    assert probs[0] < probs[1] < probs[2]
    assert np.allclose(probs, [0.0900, 0.2447, 0.6652], atol=1e-4)


def test_softmax_is_stable_for_large_scores_and_works_per_row():
    assert np.allclose(softmax(np.array([1000.0, 1000.0])), [0.5, 0.5])
    batch = softmax(np.array([[0.0, 0.0], [0.0, 100.0]]), axis=1)
    assert np.allclose(batch.sum(axis=1), [1.0, 1.0])
    assert np.allclose(batch[0], [0.5, 0.5])


def test_search_finds_the_nearest_documents():
    documents = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [-1.0, 0.0]])
    results = search(np.array([1.0, 0.0]), documents, k=2)
    assert [i for i, _ in results] == [0, 2]
    assert results[0][1] == pytest.approx(1.0)
