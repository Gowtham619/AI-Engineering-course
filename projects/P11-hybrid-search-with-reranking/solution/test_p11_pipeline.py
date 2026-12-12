import numpy as np
import pytest

from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import load_benchmark
from p11_pipeline import Pipeline, code_aware, randomization_test, report


@pytest.fixture(scope="module")
def pipeline():
    bench, model = load_benchmark(), CourseEmbedder.load()
    p = Pipeline(bench, model)
    p.tune(bench.queries["dev"][:180])
    p.train_reranker(depth=20)
    return p


def test_code_aware_analyzer():
    assert code_aware("Battery of the NV-1234") == ["battery", "of", "the", "nv", "1234", "nv-1234"]


def test_fusion_methods_return_ranked_candidates(pipeline):
    r = pipeline.retrieve("battery life of the Lumen laptop")
    assert len(r.keyword) <= 100 and len(r.dense) == 100 and r.dense_all.shape == (len(pipeline.ids),)
    for method in ("keyword", "dense", "rrf", "weighted"):
        cands = pipeline.fuse(r, method)
        assert cands and len({d for d, _ in cands}) == len(cands)
    weighted = pipeline.fuse(r, "weighted")
    assert [s["fused"] for _, s in weighted] == sorted((s["fused"] for _, s in weighted), reverse=True)
    assert all(np.isfinite(s["dense"]) for _, s in weighted)
    with pytest.raises(ValueError):
        pipeline.fuse(r, "magic")


def test_tuning_picks_settings_from_dev(pipeline):
    assert 0.5 <= pipeline.alpha <= 1.0 and pipeline.rrf_weight <= 1.0


def test_search_reranks_only_the_head(pipeline):
    q = "what is the battery life of the Lumen laptop"
    plain = pipeline.search(q, rerank_depth=None, k=50)
    reranked = pipeline.search(q, rerank_depth=20, k=50)
    assert set(plain[:20]) == set(reranked[:20]) and plain[20:] == reranked[20:]


def test_final_pipeline_beats_each_retriever_significantly(pipeline):
    test = pipeline.bench.queries["test"][:360]
    rows = {label: s for label, s, _ in report(pipeline, test)}
    final = rows["weighted fusion + reranker"]
    for single in ("BM25 (code-aware)", "embeddings"):
        assert final["all"] > rows[single]["all"] + 0.05
        assert randomization_test(rows[single]["per_query"], final["per_query"], trials=1000) < 0.01
    assert rows["RRF, equal weights"]["all"] < rows["embeddings"]["all"]
