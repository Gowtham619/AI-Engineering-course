import numpy as np
import pytest

from ann_structures import (IVFIndex, LSHIndex, NSWIndex, distances, evaluate, exact_knn,
                            make_clustered_data, recall)


@pytest.fixture(scope="module")
def dataset():
    points = make_clustered_data(1_240, 24, clusters=15)
    return points[:1_200], points[1_200:]  # data, 40 held-out queries


def test_data_is_unit_length_and_reproducible():
    a, b = make_clustered_data(50, 8, 3), make_clustered_data(50, 8, 3)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.array_equal(a, b)


def test_exact_knn_and_distances():
    data = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
    assert distances(np.array([0.0, 0.0]), data).tolist() == [0.0, 1.0, 4.0, 18.0]
    assert exact_knn(data, np.array([0.9, 0.1]), k=2) == [1, 0]


def test_recall():
    assert recall([1, 2, 3], [1, 2, 3]) == 1.0
    assert recall([1, 9, 8], [1, 2, 3]) == pytest.approx(1 / 3)
    assert recall([], [1, 2]) == 0.0


def test_lsh_finds_most_neighbours_while_scanning_little(dataset):
    data, queries = dataset
    mean_recall, scanned = evaluate(LSHIndex(data), data, queries)
    assert mean_recall > 0.8 and scanned < 0.2


def test_lsh_more_tables_means_better_recall(dataset):
    data, queries = dataset
    one = evaluate(LSHIndex(data, n_tables=1), data, queries)[0]
    many = evaluate(LSHIndex(data, n_tables=12), data, queries)[0]
    assert many > one + 0.2


def test_ivf_lists_partition_the_data(dataset):
    data, _ = dataset
    index = IVFIndex(data, n_lists=24)
    members = sorted(doc_id for members in index.lists for doc_id in members)
    assert members == list(range(len(data)))  # every vector is in exactly one list


def test_ivf_recall_grows_with_nprobe_and_is_exact_when_probing_everything(dataset):
    data, queries = dataset
    index = IVFIndex(data, n_lists=24)
    r1, s1 = evaluate(index, data, queries, nprobe=1)
    r4, s4 = evaluate(index, data, queries, nprobe=4)
    r_all, s_all = evaluate(index, data, queries, nprobe=24)
    assert r1 <= r4 <= r_all and s1 < s4 < s_all
    assert r4 > 0.9 and s4 < 0.35
    assert r_all == 1.0 and s_all == 1.0


def test_nsw_graph_degree_is_bounded(dataset):
    data, _ = dataset
    index = NSWIndex(data, m=8)
    assert max(len(links) for links in index.graph.values()) <= 16
    assert set(index.graph) == set(range(len(data)))


def test_nsw_recall_grows_with_ef_and_scans_a_fraction(dataset):
    data, queries = dataset
    index = NSWIndex(data, m=8)
    low, scanned_low = evaluate(index, data, queries, ef=10)
    high, scanned_high = evaluate(index, data, queries, ef=60)
    assert low < high and scanned_low < scanned_high
    assert high > 0.95 and scanned_high < 0.3


def test_every_index_returns_k_sorted_nearest_first(dataset):
    data, queries = dataset
    query = queries[0]
    for index, params in ((LSHIndex(data), {}), (IVFIndex(data, n_lists=24), {"nprobe": 6}),
                          (NSWIndex(data), {"ef": 40})):
        found = index.query(query, 5, **params)
        d = distances(query, data[found])
        assert len(found) == 5 and list(d) == sorted(d)
