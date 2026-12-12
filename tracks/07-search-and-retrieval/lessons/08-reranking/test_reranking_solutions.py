from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import load_benchmark
from reranking import FeatureReranker, FirstStage
from reranking_solutions import FEATURE_NAMES, depth_sweep, feature_weights


def test_weights_and_depth():
    bench, model = load_benchmark(), CourseEmbedder.load()
    stage = FirstStage(bench, model)
    reranker = FeatureReranker(bench, stage)
    weights = dict(feature_weights(reranker))
    assert set(weights) == set(FEATURE_NAMES) and weights["exact code match"] > 0
    rows = depth_sweep(bench, stage, reranker, bench.queries["dev"][:90], depths=(5, 50))
    assert rows[1][1] >= rows[0][1] - 0.01
