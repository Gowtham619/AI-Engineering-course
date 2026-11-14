import pytest

from pretraining import (SAMPLE_DOCUMENTS, clean_corpus, compute_optimal_tokens, fingerprint, gpu_hours,
                         inference_flops, jaccard, normalize, quality_problem, shingles, training_cost,
                         training_flops, weights_gigabytes)


def test_training_flops_matches_the_published_figure_for_gpt3():
    assert training_flops(175e9, 300e9) == pytest.approx(3.15e23)          # the paper reports 3.14e23
    assert inference_flops(175e9, 300e9) == pytest.approx(training_flops(175e9, 300e9) / 3)


def test_gpu_hours_and_cost():
    assert gpu_hours(3.6e18, gpu_flops_per_second=1e15, utilization=1.0) == pytest.approx(1.0)
    assert gpu_hours(3.6e18, gpu_flops_per_second=1e15, utilization=0.5) == pytest.approx(2.0)
    assert training_cost(1e9, 1e9, dollars_per_gpu_hour=2.0, utilization=1.0) == pytest.approx(6e18 / 3.6e18 * 2)


def test_rules_of_thumb():
    assert compute_optimal_tokens(1e9) == 20e9
    assert weights_gigabytes(7e9, bits=16) == pytest.approx(14.0)
    assert weights_gigabytes(7e9, bits=4) == pytest.approx(3.5)


def test_normalize_and_fingerprint_ignore_case_and_spacing():
    assert normalize("  The   Cat\n sat ") == "the cat sat"
    assert fingerprint("The cat  sat") == fingerprint("the cat sat\n")
    assert fingerprint("the cat sat") != fingerprint("the cat sat.")


def test_shingles_and_jaccard():
    assert shingles("a b c d e f", k=5) == {("a", "b", "c", "d", "e"), ("b", "c", "d", "e", "f")}
    assert shingles("a b", k=5) == {("a", "b")}
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5 and jaccard(set(), set()) == 1.0


def test_quality_rules():
    good = "byte pair encoding builds a vocabulary by merging the most frequent adjacent pair of symbols " \
           "again and again until the vocabulary is the size you asked for"
    assert quality_problem(good) is None
    assert quality_problem("too short") == "too short"
    assert quality_problem("x1 " * 30 + "$$$$ #### 1234 5678 %%%% ^^^^ &&&& **** (((( ))))" * 3) == "mostly symbols"
    assert quality_problem("spam " * 40) == "repetitive"


def test_pipeline_on_the_sample():
    report = clean_corpus(SAMPLE_DOCUMENTS)
    assert report.total == 7 and len(report.kept) == 2
    assert report.dropped == {"too short": 1, "mostly symbols": 1, "repetitive": 1,
                              "exact duplicate": 1, "near duplicate": 1}
    assert clean_corpus(SAMPLE_DOCUMENTS, near_duplicate_threshold=0.99).dropped["near duplicate"] == 0


def test_more_data_closes_the_gap_between_training_and_validation_loss():
    pytest.importorskip("torch")
    from pretraining import data_scaling

    small, large = data_scaling(sizes=(30, 600), steps=250)
    assert small[1] < large[1]                                             # token counts
    assert small[3] - small[2] > large[3] - large[2]                       # the gap shrinks
    assert large[3] < small[3]                                             # and validation loss falls
