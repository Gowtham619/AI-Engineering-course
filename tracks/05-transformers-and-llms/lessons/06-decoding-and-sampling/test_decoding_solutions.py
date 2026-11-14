import math

import pytest

torch = pytest.importorskip("torch")

from decoding import train_story_model  # noqa: E402
from decoding_solutions import (constrained_answer, entropy, min_p_filter, nucleus_size,  # noqa: E402
                                option_constraint)


def test_entropy():
    assert entropy(torch.zeros(8)) == pytest.approx(math.log(8))
    assert entropy(torch.tensor([100.0, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-6)
    assert entropy(torch.tensor([0.0, float("-inf")])) == pytest.approx(0.0)


def test_min_p_is_relative_to_the_top_token():
    logits = torch.tensor([0.6, 0.3, 0.05, 0.05]).log()
    assert torch.isfinite(min_p_filter(logits, 0.4)).tolist() == [True, True, False, False]
    assert torch.isfinite(min_p_filter(logits, 0.05)).all()
    flat = torch.zeros(6)
    assert torch.isfinite(min_p_filter(flat, 0.9)).all()           # nothing is pruned when all are equally likely


def test_nucleus_size():
    assert nucleus_size(torch.tensor([0.97, 0.01, 0.01, 0.01]).log(), 0.9) == 1
    assert nucleus_size(torch.zeros(10), 0.9) == 9


@pytest.fixture(scope="module")
def trained():
    return train_story_model(steps=300, n_stories=400, vocab_size=400,
                             config={"context": 48, "n_layer": 2, "n_head": 2, "d_model": 48})


def test_option_constraint_walks_through_an_option_token_by_token(trained):
    _, tokenizer = trained
    stop = tokenizer.encode("\n")[0]
    options = [" kite", " key", "astronaut"]
    allowed = option_constraint(tokenizer, prompt_length=2, options=options, stop=stop)
    firsts = {tokenizer.encode(o)[0] for o in options}
    assert set(allowed([7, 7])) == firsts
    kite = tokenizer.encode(" kite")
    assert allowed([7, 7] + kite) == [stop]
    astronaut = tokenizer.encode("astronaut")
    assert len(astronaut) > 1 and allowed([7, 7] + astronaut[:1]) == [astronaut[1]]


def test_constrained_answer_is_always_one_of_the_options(trained):
    model, tokenizer = trained
    prompt = "tom the dog lived in a farm. one day he found a red"
    for options in ([" kite", " key"], [" banana", "astronaut"]):
        for seed in range(3):
            assert constrained_answer(model, tokenizer, prompt, options, seed=seed, temperature=1.0) in options
