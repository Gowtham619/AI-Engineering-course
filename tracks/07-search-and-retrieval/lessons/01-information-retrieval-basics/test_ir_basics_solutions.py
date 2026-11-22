import pytest

from aicourse.searchdata import load_benchmark
from ir_basics import bm25_run, pooled_qrels, synonym_analyzer
from ir_basics_solutions import bootstrap_interval, kendall_tau, ndcg_linear, pooling_bias


def test_linear_gain_and_interval():
    assert ndcg_linear(["d1", "d4"], {"d1": 2, "d4": 1}, 5) == 1.0
    assert ndcg_linear(["d4", "d1"], {"d1": 2, "d4": 1}, 5) < 1.0
    low, high = bootstrap_interval([0.0, 1.0] * 50)
    assert low < 0.5 < high


def test_pooling_bias_and_its_limit():
    bench = load_benchmark()
    test = bench.queries["test"][:150]
    ids = [q for q, _ in test]
    full = {q: bench.qrels[q] for q in ids}
    bm25, synonyms = bm25_run(bench, test), bm25_run(bench, test, synonym_analyzer)
    (_, shallow, true), (_, deep, _) = pooling_bias(full, bm25, synonyms, depths=(1, 100))
    assert abs(shallow - true) > 0.03 and deep != pytest.approx(true, abs=0.005)
    # A pool cannot contain what no pooled system retrieved; pooling from a run that lists every document is exact.
    everything = {q: list(bench.docs) for q in ids}
    assert pooled_qrels(full, [everything], len(bench.docs)) == full


def test_kendall_tau():
    assert kendall_tau([1, 2, 3], [10, 20, 30]) == 1.0 and kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0
