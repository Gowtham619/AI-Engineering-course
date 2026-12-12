import pytest

from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import load_benchmark
from hybrid import as_run, by_type, dense_results, keyword_results, normalize, randomization_test, rrf, tune_alpha, weighted

A = {"q": [("d1", 10.0), ("d2", 5.0), ("d3", 1.0)]}
B = {"q": [("d3", 0.9), ("d1", 0.8), ("d4", 0.1)]}


def test_rrf_uses_only_ranks():
    fused = dict(rrf(A, B)["q"])
    assert fused["d1"] == pytest.approx(1 / 61 + 1 / 62) and fused["d4"] == pytest.approx(1 / 63)
    assert rrf(A, B)["q"][0][0] == "d1"
    assert rrf({"q": [("x", 1e9), ("y", 1.0)]}, k=60)["q"] == rrf({"q": [("x", 2.0), ("y", 1.0)]}, k=60)["q"]
    assert dict(rrf(A, B, weights=(0.0, 1.0))["q"])["d2"] == 0.0


def test_normalize():
    assert normalize(A["q"], "min-max") == {"d1": 1.0, "d2": pytest.approx(4 / 9), "d3": 0.0}
    z = normalize(A["q"], "z-score")
    assert sum(z.values()) == pytest.approx(0.0, abs=1e-9)
    assert normalize([("d", 3.0)], "min-max") == {"d": 1.0} and normalize(A["q"], "none")["d1"] == 10.0
    with pytest.raises(ValueError):
        normalize(A["q"], "other")


def test_weighted_extremes_reproduce_each_retriever():
    assert [d for d, _ in weighted(A, B, 0.0)["q"]][:3] == ["d1", "d2", "d3"]
    dense_only = dict(weighted(A, B, 1.0)["q"])
    assert [d for d, _ in weighted(A, B, 1.0)["q"]][:2] == ["d3", "d1"]
    assert dense_only["d2"] == dense_only["d4"]            # d2 is missing from B, so it gets B's lowest score
    assert {d for d, _ in weighted(A, B, 0.5)["q"]} == {"d1", "d2", "d3", "d4"}


@pytest.fixture(scope="module")
def results():
    bench, model = load_benchmark(), CourseEmbedder.load()
    test = bench.queries["test"]
    return bench, test, keyword_results(bench, test), dense_results(bench, test, model)


def test_score_fusion_beats_each_retriever_and_equal_rrf_does_not(results):
    bench, test, kw, dn = results
    scores = {label: by_type(bench, r, test)["all"] for label, r in
              (("bm25", kw), ("dense", dn), ("rrf", rrf(kw, dn)), ("weighted", weighted(kw, dn, 0.9, "z-score")))}
    assert scores["weighted"] > scores["dense"] > scores["bm25"]
    assert scores["rrf"] < scores["dense"]
    assert by_type(bench, weighted(kw, dn, 0.9, "z-score"), test)["code"] > by_type(bench, dn, test)["code"] + 0.03


def test_tuning_and_significance(results):
    bench, test, kw, dn = results
    alpha, score = tune_alpha(bench, kw, dn, test[:200], "z-score", grid=(0.0, 0.5, 0.9, 1.0))
    assert alpha in (0.5, 0.9) and 0 < score <= 1
    assert randomization_test([0.5] * 20, [0.5] * 20) == pytest.approx(1.0, abs=0.01)
    assert len(as_run(kw, 5)[test[0][0]]) == 5
