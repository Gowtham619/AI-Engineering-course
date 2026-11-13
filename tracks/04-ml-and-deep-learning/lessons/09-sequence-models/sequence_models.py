"""Lesson 4.9: recurrent networks, LSTMs, and the long-range problem that led to attention.

    uv run --group dl python tracks/04-ml-and-deep-learning/lessons/09-sequence-models/sequence_models.py
"""
from __future__ import annotations

import torch
from torch import nn


# --- The cells, from scratch --------------------------------------------------------------------

def rnn_cell(x: torch.Tensor, h: torch.Tensor, w_ih: torch.Tensor, w_hh: torch.Tensor,
             b_ih: torch.Tensor, b_hh: torch.Tensor) -> torch.Tensor:
    """One step of a simple recurrent network.

    The new hidden state mixes the current input with the previous hidden
    state. x: (batch, input). h: (batch, hidden). Returns the new h.
    """
    return torch.tanh(x @ w_ih.T + b_ih + h @ w_hh.T + b_hh)


def lstm_cell(x: torch.Tensor, h: torch.Tensor, c: torch.Tensor, w_ih: torch.Tensor,
              w_hh: torch.Tensor, b_ih: torch.Tensor, b_hh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of an LSTM. Returns the new (h, c).

    c is the cell state: a memory that is changed only by being scaled and
    added to. Three gates, each a value between 0 and 1 per unit, control it.
    """
    gates = x @ w_ih.T + b_ih + h @ w_hh.T + b_hh
    i, f, g, o = gates.chunk(4, dim=1)
    i = torch.sigmoid(i)            # input gate: how much new information to write
    f = torch.sigmoid(f)            # forget gate: how much of the old memory to keep
    g = torch.tanh(g)               # the candidate values to write
    o = torch.sigmoid(o)            # output gate: how much of the memory to reveal
    c = f * c + i * g               # keep some of the old, add some of the new
    h = o * torch.tanh(c)
    return h, c


def run_rnn(xs: torch.Tensor, cell: nn.RNNCell) -> torch.Tensor:
    """Apply a cell along a sequence. xs: (batch, time, input). Returns the last hidden state."""
    h = torch.zeros(xs.shape[0], cell.hidden_size)
    for t in range(xs.shape[1]):
        h = cell(xs[:, t], h)       # the same weights at every time step
    return h


def set_forget_bias(lstm: nn.LSTM, value: float) -> None:
    """Start the forget gates open, so the cell state is kept by default.

    PyTorch stores the gate biases in the order input, forget, cell, output.
    """
    hidden = lstm.hidden_size
    with torch.no_grad():
        lstm.bias_ih_l0[hidden:2 * hidden].fill_(value)
        lstm.bias_hh_l0[hidden:2 * hidden].zero_()


# --- How far back does the gradient reach? ---------------------------------------------------------

def gradient_to_first_input(kind: str, length: int, hidden: int = 32, seed: int = 0,
                            forget_bias: float | None = None) -> float:
    """Norm of d(last hidden state) / d(first input) for a sequence of `length` steps.

    A small value means the first input can barely influence the final state,
    so the network cannot learn to remember it.
    """
    torch.manual_seed(seed)
    xs = torch.randn(1, length, 8, requires_grad=True)
    if kind == "rnn":
        layer: nn.Module = nn.RNN(8, hidden, batch_first=True)
    else:
        layer = nn.LSTM(8, hidden, batch_first=True)
        if forget_bias is not None:
            set_forget_bias(layer, forget_bias)
    output, _ = layer(xs)
    output[0, -1].sum().backward()
    return xs.grad[0, 0].norm().item()


# --- A task that needs memory ----------------------------------------------------------------------

def remember_first_batch(batch: int, length: int, vocabulary: int, generator: torch.Generator):
    """Random token sequences. The label is the first token, so the model must
    carry it across the whole sequence."""
    tokens = torch.randint(0, vocabulary, (batch, length), generator=generator)
    return tokens, tokens[:, 0]


class SequenceClassifier(nn.Module):
    """Embed tokens, run a recurrent layer over them, classify from the final hidden state."""

    def __init__(self, kind: str, vocabulary: int, hidden: int = 32,
                 forget_bias: float | None = None) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocabulary, 16)
        recurrent = nn.RNN if kind == "rnn" else nn.LSTM
        self.recurrent = recurrent(16, hidden, batch_first=True)
        if forget_bias is not None:
            set_forget_bias(self.recurrent, forget_bias)
        self.out = nn.Linear(hidden, vocabulary)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        states, _ = self.recurrent(self.embed(tokens))      # (batch, time, hidden)
        return self.out(states[:, -1])                      # use the last time step only


def train_remember_first(kind: str, length: int, steps: int = 400, vocabulary: int = 4,
                         seed: int = 0, forget_bias: float | None = None) -> float:
    """Train on the remember-the-first-token task and return accuracy on fresh sequences."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = SequenceClassifier(kind, vocabulary, forget_bias=forget_bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        tokens, labels = remember_first_batch(64, length, vocabulary, generator)
        loss = nn.functional.cross_entropy(model(tokens), labels)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    tokens, labels = remember_first_batch(1000, length, vocabulary, generator)
    with torch.no_grad():
        return (model(tokens).argmax(dim=1) == labels).float().mean().item()


# --- A character-level language model ----------------------------------------------------------------

class CharLM(nn.Module):
    """Predict the next character from the ones before it."""

    def __init__(self, vocabulary: int, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocabulary, 32)
        self.lstm = nn.LSTM(32, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocabulary)

    def forward(self, tokens: torch.Tensor, state=None):
        states, state = self.lstm(self.embed(tokens), state)
        return self.out(states), state                      # logits at every position


def encode(text: str) -> tuple[torch.Tensor, list[str]]:
    characters = sorted(set(text))
    index = {c: i for i, c in enumerate(characters)}
    return torch.tensor([index[c] for c in text]), characters


def train_char_lm(text: str, steps: int = 300, context: int = 32, seed: int = 0):
    """Train on random windows of the text. Inputs are characters 0..n-1 of a
    window and targets are characters 1..n: every position predicts its successor."""
    torch.manual_seed(seed)
    data, characters = encode(text)
    model = CharLM(len(characters))
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(steps):
        starts = torch.randint(0, len(data) - context - 1, (32,))
        windows = torch.stack([data[s:s + context + 1] for s in starts])
        logits, _ = model(windows[:, :-1])
        loss = nn.functional.cross_entropy(logits.reshape(-1, len(characters)), windows[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, characters, losses


@torch.no_grad()
def generate(model: CharLM, characters: list[str], prompt: str, length: int, seed: int = 0) -> str:
    """Sample one character at a time, feeding each back in as the next input."""
    generator = torch.Generator().manual_seed(seed)
    index = {c: i for i, c in enumerate(characters)}
    tokens = torch.tensor([[index[c] for c in prompt]])
    logits, state = model(tokens)
    text = prompt
    for _ in range(length):
        probabilities = torch.softmax(logits[0, -1], dim=0)
        token = torch.multinomial(probabilities, 1, generator=generator)
        text += characters[token.item()]
        logits, state = model(token.view(1, 1), state)      # the state carries the history
    return text


TEXT = ("the quick brown fox jumps over the lazy dog. the lazy dog sleeps in the sun. "
        "the quick fox runs through the woods. the sun sets over the quiet woods. ") * 8


if __name__ == "__main__":
    print("gradient reaching the first input, by sequence length")
    print(f"{'length':>6} {'RNN':>10} {'LSTM':>10} {'LSTM, forget bias 3':>20}")
    for length in (5, 20, 50, 100):
        print(f"{length:>6} {gradient_to_first_input('rnn', length):>10.1e} "
              f"{gradient_to_first_input('lstm', length):>10.1e} "
              f"{gradient_to_first_input('lstm', length, forget_bias=3.0):>20.1e}")

    print("\naccuracy at remembering the first of 4 tokens (chance is 25%)")
    print(f"{'length':>6} {'RNN':>8} {'LSTM':>8} {'LSTM, forget bias 3':>20}")
    for length in (5, 20, 40, 80):
        print(f"{length:>6} {train_remember_first('rnn', length):>8.1%} "
              f"{train_remember_first('lstm', length):>8.1%} "
              f"{train_remember_first('lstm', length, forget_bias=3.0):>20.1%}")

    model, characters, losses = train_char_lm(TEXT)
    print(f"\ncharacter model: loss {losses[0]:.2f} -> {losses[-1]:.2f} ({len(characters)} characters)")
    print("sample:", repr(generate(model, characters, "the ", 80)))
