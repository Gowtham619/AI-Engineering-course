import pytest

from reasoning_and_vision import (END, EQUALS, SEP, fit_within, image_tokens, majority_accuracy, parity_example,
                                  parity_split, request_cost, self_consistency)


def test_majority_accuracy():
    assert majority_accuracy(0.7, 1) == pytest.approx(0.7)
    assert majority_accuracy(0.6, 3) == pytest.approx(0.6 ** 3 + 3 * 0.6 ** 2 * 0.4)      # 0.648
    assert majority_accuracy(0.5, 9) == pytest.approx(0.5)
    assert majority_accuracy(0.8, 11) > majority_accuracy(0.8, 3) > 0.8
    assert majority_accuracy(0.4, 11) < majority_accuracy(0.4, 3) < 0.4                  # voting amplifies errors too
    assert majority_accuracy(0.7, 2) == pytest.approx(0.7)                              # ties broken at random


def test_self_consistency():
    assert self_consistency(["42", "42", "41", "42", "7"]) == ("42", 0.6)
    assert self_consistency(["a"]) == ("a", 1.0)


def test_thinking_is_billed_as_output():
    assert request_cost(1000, 0, 200, 3.0, 15.0) == pytest.approx(0.006)
    assert request_cost(1000, 4000, 200, 3.0, 15.0) == pytest.approx(0.066)


def test_parity_examples():
    assert parity_example([1, 0, 1, 1], scratchpad=False) == [1, 0, 1, 1, EQUALS, 1, END]
    assert parity_example([1, 0, 1, 1], scratchpad=True) == [1, 0, 1, 1, SEP, 1, 1, 0, 1, EQUALS, 1, END]
    train, test = parity_split(6)
    assert len(train) + len(test) == 64 and not {tuple(s) for s in train} & {tuple(s) for s in test}


def test_image_token_arithmetic():
    assert image_tokens(224, 224, 14) == 256
    assert image_tokens(225, 224, 14) == 17 * 16                         # a partial patch still costs a token
    assert fit_within(4032, 3024, 1568) == (1568, 1176)
    assert fit_within(800, 600, 1568) == (800, 600)                      # never scaled up


def test_patchify_cuts_the_image_into_tiles():
    torch = pytest.importorskip("torch")
    from reasoning_and_vision import build_vit, patchify

    image = torch.arange(16.0).reshape(1, 1, 4, 4)
    patches = patchify(image, 2)
    assert patches.shape == (1, 4, 4)
    assert patches[0].tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]
    colour = torch.randn(3, 3, 8, 8)
    assert patchify(colour, 4).shape == (3, 4, 48)
    model = build_vit(patch=2)
    assert model.tokens(torch.randn(5, 1, 8, 8)).shape == (5, 16, 64) and model(torch.randn(5, 1, 8, 8)).shape == (5, 10)


def test_a_scratchpad_makes_parity_learnable():
    pytest.importorskip("torch")
    from reasoning_and_vision import train_parity

    _, direct = train_parity(scratchpad=False, n_bits=8, steps=500)
    _, stepwise = train_parity(scratchpad=True, n_bits=8, steps=800)
    assert direct < 0.7 and stepwise > 0.95


def test_vision_transformer_learns_digits_and_needs_positions():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from reasoning_and_vision import train_vit

    tokens, accuracy = train_vit(patch=4, steps=200)
    assert tokens == 4 and accuracy > 0.85
    assert train_vit(patch=4, steps=200, use_positions=False)[1] < accuracy
