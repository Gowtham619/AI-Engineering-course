"""P08 starter: instruction-tune a small model with LoRA, then preference-tune it with DPO.

Copy this file into your own repository as p08_tuning.py and fill in the TODOs.
The brief is in ../README.md.

    uv sync --group dl
    uv run --group dl python p08_tuning.py

You may import the course's tokenizer, model and corpus (aicourse.bpe,
aicourse.tinygpt, aicourse.tinytext): you built them in P07. Write the
dataset, LoRA, DPO, the checkers and the evaluation yourself.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, train_gpt  # noqa: F401
from aicourse.tinytext import generate_stories, train_val_split  # noqa: F401

CONTEXT = 112                       # long enough for an instruction plus a whole story


@dataclass(frozen=True)
class Example:
    kind: str                       # "qa" or "story"
    prompt: str                     # "instruction: ... response:"
    response: str                   # starts with a space
    name: str
    animal: str


# --- 1. Data ---------------------------------------------------------------------------------------------------

def make_examples(stories: list[str], seed: int = 0) -> list[Example]:
    # TODO: about half questions about a story ("who / what / where"), about half
    # "write a story about <name> the <animal>." with the real story as the response.
    raise NotImplementedError


def sft_batch(tokenizer: BPETokenizer, examples: list[Example]) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: inputs and targets; loss only on the response and its end marker; right padding with -100 targets.
    raise NotImplementedError


# --- 2. Checkers: decide what "correct" means before you train ------------------------------------------------------

def story_valid(story: str) -> bool:
    # TODO: strict. Every sentence must be one of the corpus's sentence patterns, in order, and the story
    # must be consistent (one name with its pronoun and possessive, one object). Check it accepts every real
    # story from generate_stories and rejects broken ones you write by hand.
    raise NotImplementedError


def follows_instruction(example: Example, story: str) -> bool:
    raise NotImplementedError       # TODO: valid, and about the requested name and animal


# --- 3. LoRA ---------------------------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float) -> None:
        super().__init__()
        raise NotImplementedError   # TODO: freeze base; A small random, B zero


def add_lora(model: GPT, r: int = 8, alpha: float = 16.0) -> GPT:
    raise NotImplementedError       # TODO: freeze everything, wrap the layers you choose


def fine_tune(model: GPT, tokenizer: BPETokenizer, examples: list[Example], steps: int) -> list[float]:
    raise NotImplementedError


# --- 4. DPO ------------------------------------------------------------------------------------------------------------

def preference_pairs(model: GPT, tokenizer: BPETokenizer, examples: list[Example]) -> list[tuple[str, str, str]]:
    # TODO: sample several responses per story instruction; keep (prompt, chosen, rejected) where one
    # follows the instruction and another does not.
    raise NotImplementedError


def train_dpo(policy: GPT, reference: GPT, tokenizer: BPETokenizer, pairs: list[tuple[str, str, str]],
              steps: int) -> list[float]:
    raise NotImplementedError       # TODO: the DPO loss from lesson 5.10; the first loss must be ln 2


# --- 5. Evaluation ---------------------------------------------------------------------------------------------------------

def evaluate(model: GPT, tokenizer: BPETokenizer, examples: list[Example]) -> dict[str, list[bool]]:
    # TODO: per-example outcomes: QA exact match; follows the instruction greedily; follows it when sampled
    # at temperature 1 (fixed seeds, the same for every stage); valid story.
    raise NotImplementedError


def wilson(outcomes: list[bool]) -> tuple[float, float]:
    raise NotImplementedError


def mcnemar(a: list[bool], b: list[bool]) -> float:
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: pretrain the base; build train and test instructions from stories the base never saw;
    # evaluate base, then LoRA SFT, then DPO on the same test set; print a table with intervals and
    # paired p-values for base -> sft and sft -> dpo.
    raise NotImplementedError
