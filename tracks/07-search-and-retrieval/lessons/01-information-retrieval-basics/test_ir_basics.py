import math

import pytest

from aicourse.ireval import (average_precision, dcg, evaluate, ndcg_at_k, precision_at_k, read_qrels, read_trec_run,
                             reciprocal_rank, recall_at_k, write_qrels, write_trec_run)
from aicourse.searchdata import load_benchmark
from ir_basics import (bm25_run, judged_fraction, oracle_run, pooled_qrels, random_run, randomization_test,
                       synonym_analyzer)

REL = {"d1": 2, "d4": 1}


def test_metrics_on_the_worked_example():
    good, mid = ["d1", "d4", "d2", "d3", "d5"], ["d2", "d1", "d3", "d4", "d5"]
    assert precision_at_k(good, REL, 2) == 1.0 and precision_at_k(mid, REL, 2) == 0.5
    assert recall_at_k(mid, REL, 2) == 0.5 and recall_at_k(mid, REL, 2, min_grade=2) == 1.0
    assert reciprocal_rank(mid, REL, 5) == 0.5 and reciprocal_rank(["x"], REL, 5) == 0
    assert ndcg_at_k(good, REL, 5) == 1.0
    assert ndcg_at_k(mid, REL, 5) == pytest.approx((3 / math.log2(3) + 1 / math.log2(5)) / (3 + 1 / math.log2(3)))
    assert average_precision(mid, REL, 5) == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert dcg([]) == 0 and ndcg_at_k(good, {}, 5) == 0


def test_evaluate_scores_missing_queries_as_zero():
    qrels = {"q1": REL, "q2": {"d9": 2}}
    m = evaluate({"q1": ["d1", "d4"]}, qrels, 10)
    assert m["ndcg@10"] == pytest.approx(0.5) and m["answer_recall@10"] == pytest.approx(0.5)


def test_trec_files_round_trip(tmp_path):
    run, qrels = {"q1": ["d3", "d1"], "q2": ["d2"]}, {"q1": {"d1": 2}, "q2": {"d2": 1, "d7": 0}}
    write_trec_run(run, tmp_path / "run.txt")
    write_qrels(qrels, tmp_path / "qrels.txt")
    assert read_trec_run(tmp_path / "run.txt") == run and read_qrels(tmp_path / "qrels.txt") == qrels


@pytest.fixture(scope="module")
def bench():
    return load_benchmark()


def test_benchmark_shape(bench):
    assert load_benchmark().docs == bench.docs
    assert {len(v) for v in bench.qrels.values()} == {4}                 # one answer and three general pages
    assert all(sorted(v.values()) == [1, 1, 1, 2] for v in bench.qrels.values())
    test_products = {p.name for p in bench.products if p.split == "test"}
    train_products = {p.name for p in bench.products if p.split == "train"}
    assert not test_products & train_products


def test_systems_are_ordered_as_expected(bench):
    test = bench.queries["test"]
    ids = [q for q, _ in test]
    scores = {name: evaluate(run, bench.qrels, 10, ids)["ndcg@10"] for name, run in
              (("random", random_run(bench, ids)), ("bm25", bm25_run(bench, test)),
               ("synonyms", bm25_run(bench, test, synonym_analyzer)), ("oracle", oracle_run(bench, ids)))}
    assert scores["random"] < 0.05 < scores["bm25"] < scores["synonyms"] < scores["oracle"] == 1.0


def test_synonym_analyzer_adds_topic_terms():
    assert "topic_battery" in synonym_analyzer("what is the charge duration of the Nova phone")
    assert not any(t.startswith("topic_") for t in synonym_analyzer("hello world"))


def test_randomization_test():
    same = [0.5] * 30
    assert randomization_test(same, same) == pytest.approx(1.0, abs=0.01)
    assert randomization_test([0.0] * 30, [1.0] * 30) < 0.01


def test_pooling_judges_only_what_was_retrieved(bench):
    test = bench.queries["test"][:60]
    ids = [q for q, _ in test]
    run = bm25_run(bench, test)
    full = {q: bench.qrels[q] for q in ids}
    pool = pooled_qrels(full, [run], 10)
    assert all(set(pool[q]) <= set(run[q][:10]) for q in ids)
    assert evaluate(run, pool, 10)["ndcg@10"] >= evaluate(run, full, 10)["ndcg@10"]
    assert judged_fraction(run, full, {q: set(run[q][:10]) for q in ids}) == 1.0
