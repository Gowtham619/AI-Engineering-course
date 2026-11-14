"""Lesson 5.4: an encoder trained with masked-language modelling, compared with a decoder.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/04-encoders-decoders-and-model-families/model_families.py

The experiment: hide a character's name where it is first mentioned and ask
each model to fill it in. The name is repeated later in the story. An encoder
can read ahead and find it. A decoder cannot.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, MLP, learning_rate_at, train_gpt
from aicourse.tinytext import CHARACTERS, generate_stories, train_val_split

MASK = "[MASK]"
NAMES = [name for name, _, _ in CHARACTERS]


class SelfAttention(nn.Module):
    """Multi-head self-attention. `causal=False` lets every position see every other."""

    def __init__(self, config: GPTConfig, causal: bool) -> None:
        super().__init__()
        self.n_head, self.causal = config.n_head, causal
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (p.view(b, t, self.n_head, d // self.n_head).transpose(1, 2) for p in self.qkv(x).chunk(3, dim=-1))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)      # the only difference
        return self.out(mixed.transpose(1, 2).reshape(b, t, d))


class EncoderBlock(nn.Module):
    def __init__(self, config: GPTConfig, causal: bool = False) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(config.d_model), nn.LayerNorm(config.d_model)
        self.attention, self.mlp = SelfAttention(config, causal), MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    """A BERT-style model: the same stack as the GPT, with bidirectional attention."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context, config.d_model)
        self.blocks = nn.ModuleList(EncoderBlock(config) for _ in range(config.n_layer))
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        """One vector per token, each informed by the whole sequence: (batch, time, d_model)."""
        x = self.token_embedding(tokens) + self.position_embedding(torch.arange(tokens.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(tokens))


def mask_tokens(tokens: torch.Tensor, mask_id: int, vocab_size: int, generator: torch.Generator,
                rate: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT's corruption. Returns (corrupted input, boolean map of positions to predict).

    Of the chosen positions, 80% become [MASK], 10% become a random token and
    10% are left unchanged. The model never knows which positions it will be
    asked about, so it has to keep a good representation of every token.
    """
    chosen = torch.rand(tokens.shape, generator=generator) < rate
    roll = torch.rand(tokens.shape, generator=generator)
    corrupted = tokens.clone()
    corrupted[chosen & (roll < 0.8)] = mask_id
    random_tokens = torch.randint(0, vocab_size, tokens.shape, generator=generator)
    swap = chosen & (roll >= 0.8) & (roll < 0.9)
    corrupted[swap] = random_tokens[swap]
    return corrupted, chosen


def train_encoder(model: Encoder, data: torch.Tensor, mask_id: int, steps: int, batch_size: int = 32,
                  learning_rate: float = 1e-3, mask_rate: float = 0.3, seed: int = 0) -> list[float]:
    """Masked-language modelling: the loss counts only the chosen positions.

    BERT masked 15%. This small model on a small corpus learns faster at 30%:
    more positions give a training signal on every step (see the lesson).
    """
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    context, losses = model.config.context, []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(step, steps, learning_rate, min(100, steps // 10 + 1))
        starts = torch.randint(0, len(data) - context, (batch_size,), generator=generator)
        tokens = torch.stack([data[s:s + context] for s in starts])
        corrupted, chosen = mask_tokens(tokens, mask_id, model.config.vocab_size, generator, mask_rate)
        loss = F.cross_entropy(model(corrupted)[chosen], tokens[chosen])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses


def prepare(n_stories: int = 2000, vocab_size: int = 512):
    train_text, val_text = train_val_split(generate_stories(n_stories))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, vocab_size - 1)
    mask_id = tokenizer.add_special_token(MASK)
    return tokenizer, mask_id, torch.tensor(tokenizer.encode(train_text)), val_text.strip().split("\n")


def name_span(tokenizer: BPETokenizer, story: str) -> tuple[list[int], int, int]:
    """Tokens of a story and the [start, end) span of the first mention of the character's name."""
    words = story.split(" ")
    index = next(i for i, word in enumerate(words) if word in NAMES)
    before = " ".join(words[:index])
    prefix = tokenizer.encode(before) if before else []
    through = tokenizer.encode(" ".join(words[:index + 1]))
    return tokenizer.encode(story), len(prefix), len(through)


@torch.no_grad()
def encoder_fill_accuracy(model: Encoder, tokenizer: BPETokenizer, mask_id: int, stories: list[str]) -> float:
    """Mask the first mention of the name; count the stories in which every masked token is recovered."""
    model.eval()
    correct = 0
    for story in stories:
        tokens, start, end = name_span(tokenizer, story)
        tokens = tokens[:model.config.context]
        corrupted = torch.tensor([tokens])
        corrupted[0, start:end] = mask_id
        predicted = model(corrupted)[0, start:end].argmax(dim=-1).tolist()
        correct += predicted == tokens[start:end]
    return correct / len(stories)


@torch.no_grad()
def decoder_fill_accuracy(model: GPT, tokenizer: BPETokenizer, stories: list[str]) -> float:
    """The same question for a decoder: predict the name's tokens from the text to their left only."""
    model.eval()
    correct = asked = 0
    for story in stories:
        tokens, start, end = name_span(tokenizer, story)
        if start == 0:                       # the story opens with the name: there is nothing to its left
            continue
        logits = model(torch.tensor([tokens[:end - 1]]))[0][0]
        predicted = logits[start - 1:end - 1].argmax(dim=-1).tolist()
        correct += predicted == tokens[start:end]
        asked += 1
    return correct / max(1, asked)


def name_is_repeated(story: str) -> bool:
    return sum(word.strip(".") in NAMES for word in story.split(" ")) > 1


if __name__ == "__main__":
    tokenizer, mask_id, train_data, val_stories = prepare()
    config = GPTConfig(vocab_size=len(tokenizer), context=64, n_layer=3, n_head=4, d_model=96)

    torch.manual_seed(0)
    encoder = Encoder(config)
    losses = train_encoder(encoder, train_data, mask_id, steps=3000)
    print(f"encoder: masked-token loss {sum(losses[:20]) / 20:.2f} -> {sum(losses[-100:]) / 100:.2f}")

    torch.manual_seed(0)
    decoder = GPT(config)
    history = train_gpt(decoder, train_data, None, steps=2000, eval_every=2000)
    print(f"decoder: next-token loss -> {history['train_loss'][-1]:.2f}")

    repeated = [s for s in val_stories if name_is_repeated(s)]
    once = [s for s in val_stories if not name_is_repeated(s)]
    print(f"\nfill in the first mention of the name ({len(val_stories)} held-out stories):")
    print(f"  {'':28} {'encoder':>8} {'decoder':>8}")
    for label, group in (("all stories", val_stories), (f"name repeated later ({len(repeated)})", repeated),
                         (f"name never repeated ({len(once)})", once)):
        print(f"  {label:28} {encoder_fill_accuracy(encoder, tokenizer, mask_id, group):>8.0%} "
              f"{decoder_fill_accuracy(decoder, tokenizer, group):>8.0%}")
