import math

import pytest

torch = pytest.importorskip("torch")

from decoding import (TOY, ToyModel, allow_only, apply_temperature, beam_search, choose,  # noqa: E402
                      evaluate_settings, generate, repetition_penalty, story_ok, top_k_filter, top_p_filter,
                      train_story_model)

LOGITS = torch.tensor([2.0, 1.0, 0.0, -1.0])


def probabilities(logits):
    return torch.softmax(logits, dim=-1)


def test_temperature_sharpens_and_flattens():
    cold, normal, hot = (probabilities(apply_temperature(LOGITS, t)) for t in (0.5, 1.0, 5.0))
    assert cold[0] > normal[0] > hot[0]
    assert torch.allclose(normal, probabilities(LOGITS))
    assert hot.max() - hot.min() < 0.3                       # nearly uniform
    assert cold.argmax() == normal.argmax() == hot.argmax()  # the ranking never changes
    with pytest.raises(ValueError):
        apply_temperature(LOGITS, 0)


def test_top_k_keeps_exactly_k_tokens():
    filtered = top_k_filter(LOGITS, 2)
    assert filtered.tolist() == [2.0, 1.0, float("-inf"), float("-inf")]
    assert probabilities(filtered)[:2].sum() == pytest.approx(1.0)
    assert torch.equal(top_k_filter(LOGITS, 10), LOGITS)
    assert torch.isfinite(top_k_filter(torch.zeros(5), 2)).sum() == 2      # ties do not let extra tokens through


def test_top_p_keeps_the_smallest_sufficient_set():
    logits = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
    assert torch.isfinite(top_p_filter(logits, 0.4)).tolist() == [True, False, False, False]
    assert torch.isfinite(top_p_filter(logits, 0.8)).tolist() == [True, True, False, False]
    assert torch.isfinite(top_p_filter(logits, 0.81)).tolist() == [True, True, True, False]
    assert torch.isfinite(top_p_filter(logits, 1.0)).all()
    shuffled = torch.tensor([0.05, 0.5, 0.15, 0.3]).log()
    assert torch.isfinite(top_p_filter(shuffled, 0.8)).tolist() == [False, True, False, True]


def test_top_p_adapts_to_the_shape_of_the_distribution():
    confident = torch.tensor([0.97, 0.01, 0.01, 0.01]).log()
    unsure = torch.tensor([0.25, 0.25, 0.25, 0.25]).log()
    assert torch.isfinite(top_p_filter(confident, 0.9)).sum() == 1
    assert torch.isfinite(top_p_filter(unsure, 0.9)).sum() == 4


def test_repetition_penalty_lowers_seen_tokens_whatever_their_sign():
    out = repetition_penalty(LOGITS, [0, 3, 3], 2.0)
    assert out.tolist() == [1.0, 1.0, 0.0, -2.0]
    assert torch.equal(repetition_penalty(LOGITS, [], 2.0), LOGITS)
    assert torch.equal(repetition_penalty(LOGITS, [0, 1], 1.0), LOGITS)


def test_allow_only():
    out = allow_only(LOGITS, [1, 3])
    assert torch.isfinite(out).tolist() == [False, True, False, True]
    assert probabilities(out)[1] == pytest.approx(math.e ** 2 / (1 + math.e ** 2))


def test_greedy_is_shortsighted_and_beam_search_looks_ahead():
    greedy_tokens, greedy_score = generate(TOY, [0], 3, temperature=0, stop=5)
    beam_tokens, beam_score = beam_search(TOY, [0], 3, width=2, stop=5)
    assert greedy_tokens[:2] == [0, 1] and math.exp(greedy_score) == pytest.approx(0.25)
    assert beam_tokens == [0, 2, 3, 5] and math.exp(beam_score) == pytest.approx(0.36)
    one_tokens, one_score = beam_search(TOY, [0], 3, width=1, stop=5)
    assert one_tokens == greedy_tokens and one_score == pytest.approx(greedy_score)   # width 1 is greedy


def test_sampling_follows_the_distribution_and_is_reproducible():
    model = ToyModel({0: [0.0, 0.7, 0.3], 1: [0.0, 0.5, 0.5], 2: [0.0, 0.5, 0.5]})
    first = [generate(model, [0], 1, seed=s)[0][1] for s in range(400)]
    assert first.count(1) / 400 == pytest.approx(0.7, abs=0.07)
    assert generate(model, [0], 5, seed=3) == generate(model, [0], 5, seed=3)
    tokens, score = generate(model, [0], 1, seed=0)
    assert math.exp(score) == pytest.approx(0.7 if tokens[1] == 1 else 0.3)
    assert {generate(model, [0], 1, top_k=1, seed=s)[0][1] for s in range(20)} == {1}
    assert {generate(model, [0], 1, allowed=lambda t: [2], seed=s)[0][1] for s in range(20)} == {2}


def test_story_ok():
    good = "mia the cat lived in a town. one day she found a red ball. she gave it to her friend the dog."
    assert story_ok(good)
    assert not story_ok(good.replace("she found", "he found"))
    assert not story_ok(good[:-1])
    assert not story_ok(good + " tom took the kite.")


@pytest.fixture(scope="module")
def trained():
    return train_story_model(steps=400, n_stories=600, vocab_size=400,
                             config={"context": 48, "n_layer": 2, "n_head": 2, "d_model": 48})


def test_greedy_output_has_no_diversity_and_sampling_does(trained):
    model, tokenizer = trained
    greedy = evaluate_settings(model, tokenizer, n=6, temperature=0)
    sampled = evaluate_settings(model, tokenizer, n=6, temperature=1.0)
    assert greedy["distinct"] == pytest.approx(1 / 6)
    assert sampled["distinct"] > 0.8
    assert greedy["log_prob_per_token"] > sampled["log_prob_per_token"]


def test_high_temperature_destroys_quality_and_top_p_restores_some(trained):
    model, tokenizer = trained
    hot = evaluate_settings(model, tokenizer, n=12, temperature=2.5)
    rescued = evaluate_settings(model, tokenizer, n=12, temperature=2.5, top_p=0.5)
    assert rescued["log_prob_per_token"] > hot["log_prob_per_token"]


def test_choose_returns_a_distribution_over_the_options_only(trained):
    model, tokenizer = trained
    result = choose(model, tokenizer, "mia the cat lived in a town. one day", [" she", " he", " zzz"])
    assert sum(result.values()) == pytest.approx(1.0)
    assert result[" zzz"] < 0.01 and result[" she"] + result[" he"] > 0.99
