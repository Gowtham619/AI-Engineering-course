"""P07 starter: a BPE tokenizer and a GPT, from scratch, in one file.

Copy this file into your own repository as p07_gpt.py and fill in the TODOs.
The brief is in ../README.md.

    uv sync --group dl
    uv run --group dl python p07_gpt.py train --steps 2000 --out gpt.pt
    uv run --group dl python p07_gpt.py generate --checkpoint gpt.pt --prompt "once there was a"

Rule of the project: do not import aicourse.bpe or aicourse.tinygpt. The
corpus (aicourse.tinytext) is the only course import you may use.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from aicourse.tinytext import generate_stories

END = "<|endoftext|>"


def load_corpus(n_stories: int = 2000, seed: int = 0) -> tuple[str, str]:
    """Training and validation text, split on story boundaries, each story ending in END. Provided."""
    stories = generate_stories(n_stories, seed).strip().split("\n")
    cut = int(0.9 * len(stories))
    join = lambda part: "".join(story + END for story in part)
    return join(stories[:cut]), join(stories[cut:])


class Tokenizer:
    """Byte-level BPE with special tokens that are never split."""

    @classmethod
    def train(cls, text: str, vocab_size: int, special: list[str] | None = None) -> Tokenizer:
        # TODO: learn merges until the vocabulary, special tokens included, has vocab_size entries.
        # Special tokens must take no part in merging. Break ties deterministically.
        raise NotImplementedError

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        # TODO: with allow_special=False, special-token text is encoded as ordinary bytes.
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def state(self) -> dict:
        # TODO: everything needed to rebuild this tokenizer, as plain lists and strings.
        raise NotImplementedError


@dataclass
class Config:
    vocab_size: int
    context: int = 64
    n_layer: int = 3
    n_head: int = 4
    d_model: int = 96
    dropout: float = 0.1


class GPT(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        # TODO: embeddings, blocks (write the attention out yourself, with an explicit causal mask),
        # final norm, output layer tied to the token embedding, initialization.
        raise NotImplementedError

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None):
        # TODO: return (logits, loss). loss is None when targets is None.
        raise NotImplementedError

    @torch.no_grad()
    def generate(self, tokens: list[int], max_new_tokens: int, temperature: float = 0.8,
                 top_k: int | None = None, stop: int | None = None, seed: int = 0) -> list[int]:
        # TODO: sample one token at a time; crop to the context; stop before appending `stop`.
        raise NotImplementedError


def get_batch(data: torch.Tensor, context: int, batch_size: int, generator: torch.Generator):
    raise NotImplementedError       # TODO: random windows and the same windows shifted by one


def evaluate(model: GPT, data: torch.Tensor, batches: int = 20, seed: int = 0) -> float:
    raise NotImplementedError       # TODO: mean loss in eval mode, with a fixed seed so runs are comparable


def train(model: GPT, tokenizer: Tokenizer, train_data: torch.Tensor, val_data: torch.Tensor, steps: int,
          out: Path | None = None) -> dict:
    # TODO: AdamW, warm-up and cosine decay, gradient clipping, periodic evaluation.
    # Whenever validation loss improves, save a checkpoint to `out`.
    raise NotImplementedError


def save_checkpoint(path: Path, model: GPT, tokenizer: Tokenizer, history: dict) -> None:
    raise NotImplementedError       # TODO: config, weights, tokenizer state and history in one file


def load_checkpoint(path: Path) -> tuple[GPT, Tokenizer, dict]:
    raise NotImplementedError       # TODO: use torch.load(path, weights_only=True)


def consistent(story: str) -> dict[str, bool]:
    # TODO: does the story keep one name, the matching pronoun, one object, and end with a full stop?
    # aicourse.tinytext has CHARACTERS and OBJECTS.
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")        # TODO: --steps, --vocab-size, --out
    commands.add_parser("generate")     # TODO: --checkpoint, --prompt, --temperature, --top-k, --n
    args = parser.parse_args(argv)
    raise NotImplementedError(args.command)


if __name__ == "__main__":
    main()
