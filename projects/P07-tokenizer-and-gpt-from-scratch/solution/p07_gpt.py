"""P07 reference solution: a BPE tokenizer and a GPT, from scratch, in one file.

    uv run --group dl python p07_gpt.py train --steps 2000 --out gpt.pt
    uv run --group dl python p07_gpt.py generate --checkpoint gpt.pt --prompt "once there was a"

Nothing here imports the course's shared tokenizer or model. The only course
import is the generated story corpus.
"""
from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from aicourse.tinytext import CHARACTERS, OBJECTS, generate_stories

END = "<|endoftext|>"
CHUNK = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


# --- Tokenizer -----------------------------------------------------------------------------------

def _merge(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class Tokenizer:
    """Byte-level BPE with special tokens that are never split."""

    def __init__(self, merges: list[tuple[int, int]] | None = None, special: list[str] | None = None) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}
        for pair in merges or []:
            self._add_merge(tuple(pair))
        for token in special or []:
            self.special[token] = len(self.vocab)
            self.vocab[len(self.vocab)] = token.encode()
        self._cache: dict[str, list[int]] = {}

    def _add_merge(self, pair: tuple[int, int]) -> int:
        new_id = len(self.vocab)
        self.merges[pair] = new_id
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return new_id

    @classmethod
    def train(cls, text: str, vocab_size: int, special: list[str] | None = None) -> Tokenizer:
        """Learn merges until the vocabulary, including special tokens, has `vocab_size` entries."""
        special = special or []
        tokenizer = cls()
        for token in special:
            text = text.replace(token, "\n")                    # special tokens take no part in merging
        chunks = {tuple(chunk.encode()): n for chunk, n in Counter(CHUNK.findall(text)).items()}
        while len(tokenizer.vocab) < vocab_size - len(special):
            counts: Counter[tuple[int, int]] = Counter()
            for ids, n in chunks.items():
                for pair in zip(ids, ids[1:]):
                    counts[pair] += n
            if not counts:
                break
            pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))     # deterministic tie-break
            new_id = tokenizer._add_merge(pair)
            merged: dict[tuple[int, ...], int] = {}
            for ids, n in chunks.items():
                key = _merge(ids, pair, new_id)
                merged[key] = merged.get(key, 0) + n
            chunks = merged
        return cls(list(tokenizer.merges), special)

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk not in self._cache:
            ids = tuple(chunk.encode())
            while len(ids) > 1:
                known = [p for p in zip(ids, ids[1:]) if p in self.merges]
                if not known:
                    break
                pair = min(known, key=lambda p: self.merges[p])             # earliest-learned merge first
                ids = _merge(ids, pair, self.merges[pair])
            self._cache[chunk] = list(ids)
        return self._cache[chunk]

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """`allow_special=False` encodes special-token text as ordinary bytes: use it for untrusted input."""
        parts = [text]
        if allow_special and self.special:
            parts = re.split("(" + "|".join(map(re.escape, self.special)) + ")", text)
        ids: list[int] = []
        for part in parts:
            if allow_special and part in self.special:
                ids.append(self.special[part])
            else:
                for chunk in CHUNK.findall(part):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def __len__(self) -> int:
        return len(self.vocab)

    def state(self) -> dict:
        return {"merges": [list(pair) for pair in self.merges], "special": list(self.special)}


# --- Model ---------------------------------------------------------------------------------------

@dataclass
class Config:
    vocab_size: int
    context: int = 64
    n_layer: int = 3
    n_head: int = 4
    d_model: int = 96
    dropout: float = 0.1


class Attention(nn.Module):
    """Causal multi-head self-attention, written out in full."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        assert config.d_model % config.n_head == 0
        self.n_head = config.n_head
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(config.context, config.context)).bool(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (part.view(b, t, self.n_head, d // self.n_head).transpose(1, 2)
                   for part in self.qkv(x).chunk(3, dim=-1))                 # each (b, heads, t, head_width)
        scores = q @ k.transpose(-2, -1) / math.sqrt(d // self.n_head)       # (b, heads, t, t)
        scores = scores.masked_fill(~self.mask[:t, :t], float("-inf"))       # no looking ahead
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return self.out((weights @ v).transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(config.d_model), nn.LayerNorm(config.d_model)
        self.attention = Attention(config)
        self.mlp = nn.Sequential(nn.Linear(config.d_model, 4 * config.d_model), nn.GELU(),
                                 nn.Linear(4 * config.d_model, config.d_model), nn.Dropout(config.dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight                       # weight tying
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None):
        if tokens.shape[1] > self.config.context:
            raise ValueError("sequence longer than the context")
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.dropout(self.token_embedding(tokens) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, tokens: list[int], max_new_tokens: int, temperature: float = 0.8,
                 top_k: int | None = None, stop: int | None = None, seed: int = 0) -> list[int]:
        self.eval()
        generator = torch.Generator().manual_seed(seed)
        tokens = list(tokens)
        for _ in range(max_new_tokens):
            window = torch.tensor([tokens[-self.config.context:]])
            logits = self(window)[0][0, -1]
            if temperature == 0:
                next_token = int(logits.argmax())
            else:
                logits = logits / temperature
                if top_k is not None:
                    logits[logits < logits.topk(min(top_k, len(logits))).values[-1]] = float("-inf")
                next_token = int(torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator))
            if next_token == stop:
                break
            tokens.append(next_token)
        return tokens

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --- Data and training -----------------------------------------------------------------------------

def load_corpus(n_stories: int = 2000, seed: int = 0) -> tuple[str, str]:
    """Training and validation text, split on story boundaries, each story ending in END."""
    stories = generate_stories(n_stories, seed).strip().split("\n")
    cut = int(0.9 * len(stories))
    join = lambda part: "".join(story + END for story in part)
    return join(stories[:cut]), join(stories[cut:])


def get_batch(data: torch.Tensor, context: int, batch_size: int, generator: torch.Generator):
    starts = torch.randint(0, len(data) - context - 1, (batch_size,), generator=generator)
    return (torch.stack([data[s:s + context] for s in starts]),
            torch.stack([data[s + 1:s + context + 1] for s in starts]))


@torch.no_grad()
def evaluate(model: GPT, data: torch.Tensor, batches: int = 20, seed: int = 0) -> float:
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    return sum(model(*get_batch(data, model.config.context, 32, generator))[1].item()
               for _ in range(batches)) / batches


def learning_rate(step: int, steps: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def save_checkpoint(path: Path, model: GPT, tokenizer: Tokenizer, history: dict) -> None:
    torch.save({"config": asdict(model.config), "model": model.state_dict(),
                "tokenizer": tokenizer.state(), "history": history}, path)


def load_checkpoint(path: Path) -> tuple[GPT, Tokenizer, dict]:
    saved = torch.load(path, weights_only=True)
    model = GPT(Config(**saved["config"]))
    model.load_state_dict(saved["model"])
    tokenizer = Tokenizer([tuple(p) for p in saved["tokenizer"]["merges"]], saved["tokenizer"]["special"])
    return model.eval(), tokenizer, saved["history"]


def train(model: GPT, tokenizer: Tokenizer, train_data: torch.Tensor, val_data: torch.Tensor, steps: int,
          peak_lr: float = 3e-3, batch_size: int = 32, eval_every: int = 250, out: Path | None = None,
          seed: int = 0, log=None) -> dict:
    """Train, evaluating as it goes. The checkpoint at `out` always holds the best validation loss so far."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01)
    history: dict = {"step": [], "train_loss": [], "val_loss": [], "best_step": 0, "best_val_loss": float("inf")}
    recent: list[float] = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps, peak_lr, warmup=min(100, steps // 10 + 1))
        model.train()
        _, loss = model(*get_batch(train_data, model.config.context, batch_size, generator))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        recent.append(loss.item())
        if (step + 1) % eval_every == 0 or step == steps - 1:
            val_loss = evaluate(model, val_data)
            history["step"].append(step + 1)
            history["train_loss"].append(sum(recent) / len(recent))
            history["val_loss"].append(val_loss)
            recent = []
            if val_loss < history["best_val_loss"]:
                history["best_step"], history["best_val_loss"] = step + 1, val_loss
                if out is not None:
                    save_checkpoint(out, model, tokenizer, history)
            if log:
                log(f"step {step + 1:>5}  train {history['train_loss'][-1]:.3f}  val {val_loss:.3f}")
    return history


# --- Evaluation of behaviour -------------------------------------------------------------------------

def complete(model: GPT, tokenizer: Tokenizer, prompt: str, max_new_tokens: int = 70, **sampling) -> str:
    tokens = model.generate(tokenizer.encode(prompt), max_new_tokens, stop=tokenizer.special.get(END), **sampling)
    return tokenizer.decode(tokens)


def consistent(story: str) -> dict[str, bool]:
    """Does a story keep to one name, the matching pronoun, and one object?"""
    words = story.replace(".", " ").split()
    pronoun_of = {name: pronoun for name, pronoun, _ in CHARACTERS}
    names = {w for w in words if w in pronoun_of}
    pronouns = {w for w in words if w in ("he", "she")}
    return {"name": len(names) == 1,
            "pronoun": len(names) == 1 and pronouns <= {pronoun_of[next(iter(names))]},
            "object": len({w for w in words if w in OBJECTS}) == 1,
            "complete": story.rstrip().endswith(".")}


def behaviour(model: GPT, tokenizer: Tokenizer, n: int = 100) -> dict[str, float]:
    prompts = ["once there was a", "in a quiet"]
    checks = [consistent(complete(model, tokenizer, prompts[i % 2], seed=i)) for i in range(n)]
    return {key: sum(c[key] for c in checks) / n for key in checks[0]}


# --- Command line ------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--vocab-size", type=int, default=512)
    t.add_argument("--out", type=Path, default=Path("gpt.pt"))
    g = commands.add_parser("generate")
    g.add_argument("--checkpoint", type=Path, default=Path("gpt.pt"))
    g.add_argument("--prompt", default="once there was a")
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=None)
    g.add_argument("--n", type=int, default=3)
    args = parser.parse_args(argv)

    if args.command == "train":
        train_text, val_text = load_corpus()
        tokenizer = Tokenizer.train(train_text, args.vocab_size, special=[END])
        train_data, val_data = torch.tensor(tokenizer.encode(train_text)), torch.tensor(tokenizer.encode(val_text))
        torch.manual_seed(0)
        model = GPT(Config(vocab_size=len(tokenizer)))
        print(f"{len(train_data):,} training tokens, vocabulary {len(tokenizer)}, {model.n_parameters():,} parameters")
        print(f"loss before training: {evaluate(model, val_data):.3f} (ln {len(tokenizer)} = {math.log(len(tokenizer)):.3f})")
        history = train(model, tokenizer, train_data, val_data, args.steps, out=args.out, log=print)
        model, tokenizer, _ = load_checkpoint(args.out)
        print(f"best validation loss {history['best_val_loss']:.3f} at step {history['best_step']}, "
              f"perplexity {math.exp(history['best_val_loss']):.2f}")
        print("behaviour over 100 generated stories: "
              + ", ".join(f"{k} {v:.0%}" for k, v in behaviour(model, tokenizer).items()))
    else:
        model, tokenizer, _ = load_checkpoint(args.checkpoint)
        for seed in range(args.n):
            print(complete(model, tokenizer, args.prompt, temperature=args.temperature, top_k=args.top_k, seed=seed))


if __name__ == "__main__":
    main()
