import pytest

from ann_structures import IVFIndex, distances, make_clustered_data
from ann_structures_solutions import cheapest_setting, filtered_search, ivf_sweep, nsw_sweep


@pytest.fixture(scope="module")
def dataset():
    points = make_clustered_data(830, 16, clusters=10)
    return points[:800], points[800:]


def test_ivf_sweep_shows_the_recall_cost_trade_off(dataset):
    data, queries = dataset
    sweep = ivf_sweep(data, queries, n_lists=16, nprobes=[1, 2, 4, 16])
    recalls = [recall for _, recall, _ in sweep]
    scanned = [fraction for _, _, fraction in sweep]
    assert recalls == sorted(recalls) and scanned == sorted(scanned)
    assert sweep[-1][1:] == (1.0, 1.0)


def test_cheapest_setting():
    sweep = [(1, 0.60, 0.05), (4, 0.93, 0.20), (8, 0.99, 0.40), (16, 1.0, 1.0)]
    assert cheapest_setting(sweep, 0.9) == 4
    assert cheapest_setting(sweep, 0.95) == 8
    assert cheapest_setting(sweep, 1.01) is None


def test_nsw_sweep(dataset):
    data, queries = dataset
    sweep = nsw_sweep(data, queries, efs=[10, 80])
    assert sweep[0][1] <= sweep[1][1] and sweep[1][1] > 0.95


def test_filtered_search_returns_only_allowed_ids(dataset):
    data, queries = dataset
    index = IVFIndex(data, n_lists=16)
    allowed = set(range(0, 800, 7))   # roughly one document in seven
    found = filtered_search(index, queries[0], k=5, allowed=allowed, nprobe=16)
    assert len(found) == 5 and set(found) <= allowed
    # With every list probed the answer is exact: compare with brute force over the allowed set.
    ids = sorted(allowed)
    truth = [ids[i] for i in distances(queries[0], data[ids]).argsort()[:5]]
    assert found == truth
    assert filtered_search(index, queries[0], k=5, allowed={3}, nprobe=16) == [3]
