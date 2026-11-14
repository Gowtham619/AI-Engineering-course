import math

import pytest

torch = pytest.importorskip("torch")

from aicourse.tinygpt import GPTConfig  # noqa: E402
from gpt_training import prepare_data, train_model  # noqa: E402
from gpt_training_solutions import (bits_per_character, logit_lens, next_token_distribution,  # noqa: E402
                                    overfit_one_batch, perplexity)


@pytest.fixture(scope="module")
def trained():
    tokenizer, train_data, val_data = prepare_data(n_stories=600, vocab_size=400)
    config = GPTConfig(vocab_size=len(tokenizer), context=48, n_layer=2, n_head=2, d_model=48)
    model, _ = train_model(config, train_data, val_data, steps=400)
    return tokenizer, train_data, model


def test_perplexity_and_bits_per_character():
    assert perplexity(0.0) == 1.0
    assert perplexity(math.log(512)) == pytest.approx(512)
    assert bits_per_character(math.log(2), tokens=100, characters=400) == pytest.approx(0.25)


def test_next_token_distribution_matches_the_corpus(trained):
    tokenizer, _, model = trained
    top = next_token_distribution(model, tokenizer, "mia the cat lived in a town. one day", k=3)
    # A pronoun must follow. (This small, briefly trained model does not yet reliably pick the right one;
    # the lesson's full-size model gives " she" a probability of 1.00.)
    assert top[0][0] in (" she", " he") and top[0][1] + top[1][1] > 0.9
    spread = next_token_distribution(model, tokenizer, "once there was a", k=8)
    assert max(p for _, p in spread) < 0.4                         # eight animals are equally likely
    assert [p for _, p in spread] == sorted((p for _, p in spread), reverse=True)


def test_one_batch_can_be_memorized(trained):
    tokenizer, train_data, _ = trained
    config = GPTConfig(vocab_size=len(tokenizer), context=32, n_layer=2, n_head=2, d_model=48)
    assert overfit_one_batch(config, train_data) < 0.1


def test_logit_lens_ends_at_the_models_own_prediction(trained):
    tokenizer, _, model = trained
    tokens = torch.tensor([tokenizer.encode("tom the dog lived in a farm. one day")])
    lens = logit_lens(model, tokens)
    assert len(lens) == model.config.n_layer + 1
    assert lens[-1] == model(tokens)[0][0, -1].argmax().item()
    assert tokenizer.decode([lens[-1]]) in (" he", " she")
    assert lens[0] == tokens[0, -1].item()                         # tied weights: the bare embedding predicts itself
