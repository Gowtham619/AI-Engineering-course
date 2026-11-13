"""Solutions to the coding exercises for lesson 4.9."""
from __future__ import annotations

import math

import torch
from torch import nn

from sequence_models import CharLM


def recurrent_parameters(kind: str, n_input: int, n_hidden: int) -> int:
    """Exercise 1: parameters of one recurrent layer in PyTorch's layout.

    Each gate has input weights, hidden weights and two bias vectors. A simple
    RNN has 1 "gate", a GRU 3, an LSTM 4.
    """
    gates = {"rnn": 1, "gru": 3, "lstm": 4}[kind]
    return gates * (n_hidden * n_input + n_hidden * n_hidden + 2 * n_hidden)


def gru_cell(x: torch.Tensor, h: torch.Tensor, w_ih: torch.Tensor, w_hh: torch.Tensor,
             b_ih: torch.Tensor, b_hh: torch.Tensor) -> torch.Tensor:
    """Exercise 2: one step of a GRU, a lighter relative of the LSTM with two
    gates and no separate cell state."""
    i_r, i_z, i_n = (x @ w_ih.T + b_ih).chunk(3, dim=1)
    h_r, h_z, h_n = (h @ w_hh.T + b_hh).chunk(3, dim=1)
    r = torch.sigmoid(i_r + h_r)                # reset gate: how much of the past to use
    z = torch.sigmoid(i_z + h_z)                # update gate: how much of the past to keep
    n = torch.tanh(i_n + r * h_n)               # the candidate new state
    return (1 - z) * n + z * h


@torch.no_grad()
def perplexity(model: CharLM, tokens: torch.Tensor) -> float:
    """Exercise 3: perplexity of a character model on a 1-D tensor of token IDs."""
    logits, _ = model(tokens[:-1].unsqueeze(0))
    loss = nn.functional.cross_entropy(logits[0], tokens[1:])
    return math.exp(loss.item())


@torch.no_grad()
def greedy_generate(model: CharLM, characters: list[str], prompt: str, length: int) -> str:
    """Exercise 4: always take the most likely next character."""
    index = {c: i for i, c in enumerate(characters)}
    logits, state = model(torch.tensor([[index[c] for c in prompt]]))
    text = prompt
    for _ in range(length):
        token = logits[0, -1].argmax()
        text += characters[token.item()]
        logits, state = model(token.view(1, 1), state)
    return text


def last_real_state(states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Exercise 5: the hidden state at each sequence's final real token.

    states: (batch, time, hidden) from a padded batch. lengths: (batch,).
    Taking states[:, -1] would read the padding for shorter sequences.
    """
    return states[torch.arange(states.shape[0]), lengths - 1]
