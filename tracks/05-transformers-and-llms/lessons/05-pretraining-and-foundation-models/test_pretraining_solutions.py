import pytest

from pretraining import jaccard, shingles, training_flops
from pretraining_solutions import (compute_optimal_model, corpus_scale, epochs, estimated_jaccard, minhash,
                                   tokens_per_parameter)


def test_compute_optimal_model_spends_the_budget_at_the_given_ratio():
    parameters, tokens = compute_optimal_model(1.2e20)
    assert parameters == pytest.approx(1e9) and tokens == pytest.approx(20e9)
    assert training_flops(parameters, tokens) == pytest.approx(1.2e20)
    bigger, _ = compute_optimal_model(100 * 1.2e20)
    assert bigger == pytest.approx(10 * parameters)              # 100x the compute buys a 10x larger model


def test_tokens_per_parameter():
    assert tokens_per_parameter(175e9, 300e9) == pytest.approx(1.71, abs=0.01)
    assert tokens_per_parameter(70e9, 15e12) == pytest.approx(214, abs=1)


def test_minhash_estimates_jaccard():
    a = " ".join(f"word{i}" for i in range(200))
    b = " ".join(f"word{i}" for i in range(40, 240))
    true = jaccard(shingles(a), shingles(b))
    estimate = estimated_jaccard(minhash(a, n_hashes=256), minhash(b, n_hashes=256))
    assert estimate == pytest.approx(true, abs=0.1)
    assert estimated_jaccard(minhash(a), minhash(a)) == 1.0
    assert estimated_jaccard(minhash(a), minhash("something else entirely here now ok")) == 0.0
    assert len(minhash(a, n_hashes=32)) == 32


def test_corpus_scale_and_epochs():
    scale = corpus_scale(120_000)
    assert scale["words"] == 90_000 and scale["books"] == 1.0
    assert epochs(2000, 32, 64, 87_313) == pytest.approx(46.9, abs=0.1)
