"""A small GPT: a decoder-only transformer language model.

Lessons 5.2 and 5.3 build this up piece by piece. It lives in the shared
package because later lessons (fine-tuning, distillation, preference tuning,
inference) all start from it. Needs PyTorch: `uv sync --group dl`.

    from aicourse.tinygpt import GPT, GPTConfig, train_gpt

    model = GPT(GPTConfig(vocab_size=512))
    logits, loss = model(tokens, targets)
    new_tokens = model.generate(prompt_tokens, max_new_tokens=50)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    context: int = 64          # the most tokens the model can attend over
    n_layer: int = 3
    n_head: int = 4
    d_model: int = 96
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention in which each position sees only itself and earlier positions."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.query = nn.Linear(config.d_model, config.d_model)
        self.key = nn.Linear(config.d_model, config.d_model)
        self.value = nn.Linear(config.d_model, config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, d_model = x.shape
        split = lambda t: t.view(batch, time, self.n_head, d_model // self.n_head).transpose(1, 2)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        # The fused, optimized form of lesson 4.11's attention, with a causal mask built in.
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        return self.out(mixed.transpose(1, 2).reshape(batch, time, d_model))


class MLP(nn.Module):
    """The feed-forward layer: widen four times, apply a non-linearity, narrow again.
    It acts on each position separately."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.up = nn.Linear(config.d_model, 4 * config.d_model)
        self.down = nn.Linear(4 * config.d_model, config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    """One transformer block, pre-norm: each sublayer reads a normalized copy
    of the residual stream and adds its output back."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attention(self.norm1(x)))     # tokens exchange information
        x = x + self.dropout(self.mlp(self.norm2(x)))           # each token processes what it gathered
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying: the output layer reuses the embedding matrix. A token's
        # input vector and the vector used to predict it are the same.
        self.head.weight = self.token_embedding.weight
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        """The final hidden state at every position: (batch, time, d_model)."""
        _, time = tokens.shape
        if time > self.config.context:
            raise ValueError(f"sequence of {time} tokens exceeds the context of {self.config.context}")
        positions = torch.arange(time, device=tokens.device)
        x = self.dropout(self.token_embedding(tokens) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None):
        """tokens: (batch, time) of token IDs. Returns (logits, loss).

        logits: (batch, time, vocab_size), a prediction for the next token at
        every position. loss is the mean cross-entropy against `targets`, or None.
        """
        logits = self.head(self.hidden(tokens))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, generator: torch.Generator | None = None,
                 stop_token: int | None = None) -> torch.Tensor:
        """Extend each sequence in `tokens` (batch, time) by sampling one token at a time."""
        self.eval()
        for _ in range(max_new_tokens):
            window = tokens[:, -self.config.context:]              # the model sees at most `context` tokens
            logits = self(window)[0][:, -1]                        # only the last position predicts the new token
            if temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = logits.topk(min(top_k, logits.shape[-1])).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probabilities = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities.cpu(), 1, generator=generator).to(tokens.device)
            tokens = torch.cat([tokens, next_token], dim=1)
            if stop_token is not None and (next_token == stop_token).all():
                break
        return tokens

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --- Training ---------------------------------------------------------------------------------

def get_batch(data: torch.Tensor, context: int, batch_size: int,
              generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows from a long 1-D tensor of token IDs.

    The target is the input shifted by one: every position is asked to predict
    the token that follows it.
    """
    starts = torch.randint(0, len(data) - context - 1, (batch_size,), generator=generator)
    x = torch.stack([data[s:s + context] for s in starts])
    y = torch.stack([data[s + 1:s + context + 1] for s in starts])
    return x, y


@torch.no_grad()
def estimate_loss(model: GPT, data: torch.Tensor, batches: int = 20, batch_size: int = 32,
                  seed: int = 0) -> float:
    """Mean loss over several random batches, in evaluation mode."""
    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, model.config.context, batch_size, generator)
        losses.append(model(x.to(device), y.to(device))[1].item())
    return sum(losses) / len(losses)


def learning_rate_at(step: int, total_steps: int, peak: float, warmup_steps: int) -> float:
    """Linear warm-up, then cosine decay to a tenth of the peak."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def train_gpt(model: GPT, train_data: torch.Tensor, val_data: torch.Tensor | None = None,
              steps: int = 1000, batch_size: int = 32, learning_rate: float = 3e-3,
              weight_decay: float = 0.01, eval_every: int = 250, seed: int = 0,
              device: torch.device | None = None, on_eval=None) -> dict[str, list]:
    """Train a GPT on a 1-D tensor of token IDs. Returns the loss history.

    `on_eval(step, model)`, if given, is called at every evaluation point; use
    it to measure anything else about the model as training goes on.
    """
    device = device or torch.device("cpu")
    model.to(device)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history: dict[str, list] = {"step": [], "train_loss": [], "val_loss": []}
    recent: list[float] = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(step, steps, learning_rate, warmup_steps=min(100, steps // 10 + 1))
        model.train()
        x, y = get_batch(train_data, model.config.context, batch_size, generator)
        _, loss = model(x.to(device), y.to(device))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        recent.append(loss.item())
        if (step + 1) % eval_every == 0 or step == steps - 1:
            history["step"].append(step + 1)
            history["train_loss"].append(sum(recent) / len(recent))
            history["val_loss"].append(estimate_loss(model, val_data) if val_data is not None else float("nan"))
            recent = []
            if on_eval is not None:
                on_eval(step + 1, model)
    return history
