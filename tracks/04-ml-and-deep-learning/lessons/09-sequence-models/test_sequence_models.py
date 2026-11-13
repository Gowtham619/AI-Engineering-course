import math

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from sequence_models import (TEXT, SequenceClassifier, encode, generate,  # noqa: E402
                             gradient_to_first_input, lstm_cell, remember_first_batch, rnn_cell,
                             run_rnn, set_forget_bias, train_char_lm, train_remember_first)


def test_rnn_cell_matches_pytorch():
    torch.manual_seed(0)
    reference = nn.RNNCell(5, 7)
    x, h = torch.randn(3, 5), torch.randn(3, 7)
    ours = rnn_cell(x, h, reference.weight_ih, reference.weight_hh, reference.bias_ih, reference.bias_hh)
    assert torch.allclose(ours, reference(x, h), atol=1e-6)
    assert ours.shape == (3, 7) and ours.abs().max() <= 1          # tanh keeps the state bounded


def test_lstm_cell_matches_pytorch():
    torch.manual_seed(0)
    reference = nn.LSTMCell(5, 7)
    x, h, c = torch.randn(3, 5), torch.randn(3, 7), torch.randn(3, 7)
    ours_h, ours_c = lstm_cell(x, h, c, reference.weight_ih, reference.weight_hh,
                               reference.bias_ih, reference.bias_hh)
    their_h, their_c = reference(x, (h, c))
    assert torch.allclose(ours_h, their_h, atol=1e-6) and torch.allclose(ours_c, their_c, atol=1e-6)
    assert reference.weight_ih.shape == (4 * 7, 5)                 # four gates' worth of weights


def test_the_same_weights_are_used_at_every_step():
    torch.manual_seed(0)
    cell = nn.RNNCell(4, 6)
    xs = torch.randn(2, 9, 4)
    reference = nn.RNN(4, 6, batch_first=True)
    reference.load_state_dict({"weight_ih_l0": cell.weight_ih, "weight_hh_l0": cell.weight_hh,
                               "bias_ih_l0": cell.bias_ih, "bias_hh_l0": cell.bias_hh})
    assert torch.allclose(run_rnn(xs, cell), reference(xs)[0][:, -1], atol=1e-6)
    # Parameter count does not depend on the sequence length.
    assert sum(p.numel() for p in cell.parameters()) == 6 * 4 + 6 * 6 + 6 + 6


def test_gradient_vanishes_with_distance_in_a_simple_rnn():
    short, medium, long = (gradient_to_first_input("rnn", n) for n in (5, 20, 50))
    assert short > 1e-3 > medium > 1e-8 > long


def test_default_lstm_also_forgets_but_an_open_forget_gate_preserves_gradient():
    default = gradient_to_first_input("lstm", 50)
    opened = gradient_to_first_input("lstm", 50, forget_bias=3.0)
    assert default < 1e-6                              # a fresh LSTM is not automatically better
    assert opened > 1e-3                               # until its forget gates start near 1
    assert opened > 1e6 * gradient_to_first_input("rnn", 50)


def test_set_forget_bias_changes_only_the_forget_gate():
    lstm = nn.LSTM(4, 5)
    before = lstm.bias_ih_l0.clone()
    set_forget_bias(lstm, 3.0)
    assert lstm.bias_ih_l0[5:10].tolist() == [3.0] * 5
    assert torch.equal(lstm.bias_ih_l0[:5], before[:5]) and torch.equal(lstm.bias_ih_l0[10:], before[10:])


def test_memory_task_data():
    tokens, labels = remember_first_batch(8, 12, 4, torch.Generator().manual_seed(0))
    assert tokens.shape == (8, 12) and torch.equal(labels, tokens[:, 0])
    model = SequenceClassifier("lstm", vocabulary=4)
    assert model(tokens).shape == (8, 4)


def test_only_the_lstm_with_open_forget_gates_learns_to_remember():
    rnn = train_remember_first("rnn", length=20, steps=200)
    lstm = train_remember_first("lstm", length=20, steps=200, forget_bias=3.0)
    assert rnn < 0.4                                   # near the 25% chance level
    assert lstm > 0.95


def test_short_sequences_are_easy_for_a_simple_rnn():
    assert train_remember_first("rnn", length=4, steps=200) > 0.95


def test_character_model_learns_and_generates():
    model, characters, losses = train_char_lm(TEXT, steps=150)
    assert losses[0] == pytest.approx(math.log(len(characters)), abs=0.4)      # starts at chance
    assert losses[-1] < 0.5
    sample = generate(model, characters, "the ", 40)
    assert len(sample) == 44 and sample.startswith("the ") and set(sample) <= set(characters)
    assert generate(model, characters, "the ", 40) == sample                    # same seed, same text
    data, _ = encode("abca")
    assert data.tolist() == [0, 1, 2, 0]
