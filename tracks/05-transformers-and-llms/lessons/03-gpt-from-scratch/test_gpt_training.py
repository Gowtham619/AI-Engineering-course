import math

import pytest

torch = pytest.importorskip("torch")

from aicourse.tinygpt import GPTConfig, estimate_loss  # noqa: E402
from aicourse.tinytext import generate_stories, train_val_split  # noqa: E402
from gpt_training import (complete, consistency_rates, loss_by_position, prepare_data,  # noqa: E402
                          story_consistency, train_model)


@pytest.fixture(scope="module")
def setup():
    tokenizer, train_data, val_data = prepare_data(n_stories=600, vocab_size=400)
    config = GPTConfig(vocab_size=len(tokenizer), context=48, n_layer=2, n_head=2, d_model=48)
    model, history = train_model(config, train_data, val_data, steps=300)
    return tokenizer, train_data, val_data, model, history


def test_prepare_data_trains_the_tokenizer_on_the_training_part_only():
    tokenizer, train_data, val_data = prepare_data(n_stories=200, vocab_size=300)
    train_text, val_text = train_val_split(generate_stories(200))
    assert len(tokenizer) == 300
    assert tokenizer.decode(train_data.tolist()) == train_text
    assert tokenizer.decode(val_data.tolist()) == val_text
    assert len(train_data) > 8 * len(val_data)


def test_training_brings_the_loss_far_below_chance(setup):
    tokenizer, _, val_data, model, history = setup
    chance = math.log(len(tokenizer))
    assert history["val_loss"][0] < 0.5 * chance
    assert history["val_loss"][-1] < 0.8
    assert estimate_loss(model, val_data) == pytest.approx(history["val_loss"][-1], abs=0.05)
    assert abs(history["train_loss"][-1] - history["val_loss"][-1]) < 0.15       # not yet overfitting


def test_completion_continues_the_prompt_in_the_style_of_the_corpus(setup):
    tokenizer, _, _, model, _ = setup
    text = complete(model, tokenizer, "once there was a", seed=0)
    assert text.startswith("once there was a") and "\n" not in text
    assert set(text) <= set("abcdefghijklmnopqrstuvwxyz .")
    assert " named " in text or " lived " in text                   # it has learned the story shape
    assert complete(model, tokenizer, "once there was a", seed=0) == text
    assert complete(model, tokenizer, "once there was a", seed=1) != text


def test_later_positions_are_easier_to_predict_than_the_first(setup):
    _, _, val_data, model, _ = setup
    by_position = loss_by_position(model, val_data, batches=10)
    assert by_position.shape == (48,)
    assert by_position[0] > 1.5 * by_position[10:].mean()           # one token of context is not enough


def test_story_consistency_rules():
    good = "mia the cat lived in a town. one day she found a red ball. she gave it to her friend the dog."
    assert story_consistency(good) == {"name": True, "pronoun": True, "object": True}
    wrong_name = good.replace("she gave", "tom gave")
    assert story_consistency(wrong_name)["name"] is False
    wrong_pronoun = good.replace("she found", "he found")
    assert story_consistency(wrong_pronoun) == {"name": True, "pronoun": False, "object": True}
    wrong_object = good + " mia took the red kite home."
    assert story_consistency(wrong_object)["object"] is False


def test_real_stories_always_pass_the_consistency_checks():
    for story in generate_stories(200).strip().split("\n"):
        assert all(story_consistency(story).values()), story


def test_consistency_rates_are_fractions(setup):
    tokenizer, _, _, model, _ = setup
    rates = consistency_rates(model, tokenizer, n=10)
    assert set(rates) == {"name", "pronoun", "object"} and all(0 <= v <= 1 for v in rates.values())
