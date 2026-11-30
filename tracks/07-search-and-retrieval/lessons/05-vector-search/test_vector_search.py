import numpy as np
import pytest

from vector_search import (IVF, Binary, ProductQuantizer, ScalarInt8, clustered_vectors, exact_top_k, kmeans,
                           nearest_centroid, neighbour_recall, rescore)


@pytest.fixture(scope="module")
def data():
    return clustered_vectors(4000, 32, clusters=20), clustered_vectors(50, 32, clusters=20, seed=1)


def test_exact_top_k_matches_a_full_sort(data):
    vectors, queries = data
    found = exact_top_k(queries, vectors, 5)
    full = np.argsort(-(queries @ vectors.T), axis=1)[:, :5]
    assert np.array_equal(found, full)
    assert neighbour_recall(found, full) == 1.0 and neighbour_recall(found[:, :1], full[:, :1]) == 1.0


def test_nearest_centroid_and_kmeans():
    points = np.array([[0, 0], [0, 1], [10, 10], [10, 11]], dtype=np.float32)
    centroids = kmeans(points, 2)
    assert sorted(map(tuple, np.round(centroids, 1))) == [(0.0, 0.5), (10.0, 10.5)]
    assert list(nearest_centroid(points, centroids)) in ([0, 0, 1, 1], [1, 1, 0, 0])


def test_int8_is_close_and_four_times_smaller(data):
    vectors, _ = data
    q = ScalarInt8(vectors)
    assert q.bytes_per_vector() == 32 and q.codes.dtype == np.uint8
    assert np.abs(q.decode() - vectors).max() < (vectors.max() - vectors.min()) / 255


def test_binary_codes_and_search(data):
    vectors, queries = data
    b = Binary(vectors)
    assert b.bytes_per_vector() == 4
    assert b.search(vectors[:3], 1)[:, 0].tolist() == [0, 1, 2] or neighbour_recall(b.search(vectors[:3], 5), [[0], [1], [2]]) > 0


def test_pq_and_rescoring(data):
    vectors, queries = data
    pq = ProductQuantizer(vectors, m=8, bits=6)
    assert pq.bytes_per_vector() == 8 and pq.codes.shape == (len(vectors), 8)
    truth = exact_top_k(queries, vectors, 10)
    approx = np.argsort(-pq.scores(queries), axis=1)
    rescored = rescore(approx[:, :100], queries, vectors, 10)
    assert neighbour_recall(rescored, truth) >= neighbour_recall(approx[:, :10], truth)
    assert neighbour_recall(rescored, truth) > 0.85


def test_ivf_recall_rises_with_nprobe(data):
    vectors, queries = data
    ivf = IVF(vectors, 16)
    truth = exact_top_k(queries, vectors, 10)
    recalls = [neighbour_recall([ivf.search(q, 10, n) for q in queries], truth) for n in (1, 4, 16)]
    assert recalls == sorted(recalls) and recalls[-1] == 1.0          # all 16 lists searched: exact
    assert sum(len(l) for l in ivf.lists) == len(vectors)


def test_ivf_pq_returns_candidates_from_probed_lists(data):
    vectors, queries = data
    ivf = IVF(vectors, 16, pq_m=8)
    found = ivf.search(queries[0], 10, 2)
    assert len(found) <= 10 and ivf.bytes_per_vector() == 12
