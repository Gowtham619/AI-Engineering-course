import pytest

from vector_search import IVF, clustered_vectors, exact_top_k
from vector_search_solutions import cheapest_nprobe, memory_gb, truncation_quality


def test_cheapest_nprobe():
    data, probes = clustered_vectors(3000, 16, clusters=10), clustered_vectors(30, 16, clusters=10, seed=1)
    ivf = IVF(data, 8)
    nprobe, recall = cheapest_nprobe(ivf, probes, exact_top_k(probes, data, 5), 0.99)
    assert recall >= 0.99 and nprobe <= 8
    assert cheapest_nprobe(ivf, probes, exact_top_k(probes, data, 5), 1.01) is None


def test_memory_and_truncation():
    assert memory_gb(100_000_000, 768, "float32") == pytest.approx(307.2)
    assert memory_gb(100_000_000, 768, "binary") == pytest.approx(9.6)
    rows = dict(truncation_quality((128, 16)))
    assert rows[16] < rows[128]
