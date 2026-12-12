import numpy as np
import pytest

from aicourse.embedder import CourseEmbedder
from aicourse.llm import MockLLM
from aicourse.searchdata import load_benchmark
from reranking import (FeatureReranker, FirstStage, LateInteraction, evaluate_reranker, features, llm_rerank)


@pytest.fixture(scope="module")
def setup():
    bench, model = load_benchmark(), CourseEmbedder.load()
    return bench, model, FirstStage(bench, model)


def test_first_stage_candidates(setup):
    bench, _, stage = setup
    qid, text = bench.queries["test"][0]
    cands = stage.candidates(text, 50)
    assert len(cands) == 50 and len({d for d, _ in cands}) == 50
    fused = [s["fused"] for _, s in cands]
    assert fused == sorted(fused, reverse=True)
    answer = next(d for d, g in bench.qrels[qid].items() if g == 2)
    assert answer in [d for d, _ in cands]


def test_features_flag_exact_codes_and_titles():
    doc = "Lumen laptop: battery life\nThe battery life of the Lumen laptop (LU-7064) is described here."
    f = features("battery life of the LU-7064", doc, {"bm25": 3.0, "dense": 0.9, "fused": 1.2})
    assert f[:3] == [3.0, 0.9, 1.2] and f[3] == 1.0 and f[5] == 0.0
    g = features("battery life of the Lumen laptop", doc, {"bm25": 3.0, "dense": 0.9, "fused": 1.2})
    assert g[3] == 0.0 and g[5] == 1.0 and g[4] > 0


def test_feature_reranker_beats_the_first_stage(setup):
    bench, _, stage = setup
    reranker = FeatureReranker(bench, stage)
    test = bench.queries["test"][:240]
    base, _ = evaluate_reranker(bench, stage, None, test)
    better, _ = evaluate_reranker(bench, stage, reranker.rerank, test)
    assert better["all"] > base["all"] + 0.03 and better["code"] > base["code"] + 0.1


def test_late_interaction_scores_are_maxsim(setup):
    bench, model, _ = setup
    li = LateInteraction(bench, model)
    doc_id = next(iter(bench.docs))
    q = model.token_vectors("battery life")
    expected = float((q @ li.doc_tokens[doc_id].T).max(axis=1).sum())
    assert li.score("battery life", doc_id) == pytest.approx(expected)
    assert np.allclose(np.linalg.norm(model.token_vectors("battery life"), axis=1), 1)


def test_llm_rerank_parses_defensively():
    cands = [("a", "text a"), ("b", "text b"), ("c", "text c")]
    assert llm_rerank(MockLLM(["3, 1, 1, 9"]), "q", cands) == ["c", "a", "b"]
    assert llm_rerank(MockLLM(["I cannot decide"]), "q", cands) == ["a", "b", "c"]
    assert llm_rerank(MockLLM(fail_times=1), "q", cands) == ["a", "b", "c"]
    prompt = MockLLM(["1"])
    llm_rerank(prompt, "battery", cands)
    assert "[2] text b" in prompt.calls[0]["messages"][0]["content"]


def test_cross_encoder_trains_and_reranks(setup):
    pytest.importorskip("torch")
    from reranking import CrossEncoder

    bench, model, stage = setup
    ce = CrossEncoder(bench, stage, model, steps=60, batch_queries=4)
    assert np.mean(ce.losses[-10:]) < np.mean(ce.losses[:10])
    qid, text = bench.queries["test"][0]
    cands = stage.candidates(text, 10)
    assert sorted(ce.rerank(text, cands)) == sorted(d for d, _ in cands)
    ids, segs, matches = ce.encode_pairs("battery life", [cands[0][0]])
    assert ids.shape == segs.shape == matches.shape and matches.sum() > 0
