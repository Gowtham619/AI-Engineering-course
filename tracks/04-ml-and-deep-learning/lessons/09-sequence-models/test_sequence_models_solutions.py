import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from sequence_models import TEXT, encode, train_char_lm  # noqa: E402
from sequence_models_solutions import (greedy_generate, gru_cell, last_real_state, perplexity,  # noqa: E402
                                       recurrent_parameters)


@pytest.mark.parametrize("kind, layer", [("rnn", nn.RNN), ("gru", nn.GRU), ("lstm", nn.LSTM)])
def test_recurrent_parameters(kind, layer):
    assert recurrent_parameters(kind, 16, 32) == sum(p.numel() for p in layer(16, 32).parameters())


def test_gru_cell_matches_pytorch():
    torch.manual_seed(0)
    reference = nn.GRUCell(5, 7)
    x, h = torch.randn(3, 5), torch.randn(3, 7)
    ours = gru_cell(x, h, reference.weight_ih, reference.weight_hh, reference.bias_ih, reference.bias_hh)
    assert torch.allclose(ours, reference(x, h), atol=1e-6)


@pytest.fixture(scope="module")
def trained():
    model, characters, _ = train_char_lm(TEXT, steps=150)
    return model, characters


def test_perplexity_is_low_on_training_text_and_high_on_scrambled_text(trained):
    model, characters = trained
    data, _ = encode(TEXT)
    seen = perplexity(model, data[:300])
    scrambled = perplexity(model, data[:300][torch.randperm(300, generator=torch.Generator().manual_seed(0))])
    assert seen < 1.5                                   # nearly certain of each next character
    assert scrambled > 5 * seen


def test_greedy_generation_is_deterministic_and_fluent(trained):
    model, characters = trained
    text = greedy_generate(model, characters, "the quick ", 20)
    assert text == greedy_generate(model, characters, "the quick ", 20)
    assert text.startswith("the quick ") and text in TEXT     # it reproduces a passage it was trained on


def test_last_real_state_skips_padding():
    states = torch.arange(24.0).reshape(2, 4, 3)        # 2 sequences, 4 steps, hidden size 3
    picked = last_real_state(states, torch.tensor([4, 2]))
    assert picked.tolist() == [[9.0, 10.0, 11.0], [15.0, 16.0, 17.0]]
