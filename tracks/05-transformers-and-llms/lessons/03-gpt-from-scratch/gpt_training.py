"""Lesson 5.3: train a GPT on a small corpus, generate from it, and measure what it learned.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/03-gpt-from-scratch/gpt_training.py

The model is in src/aicourse/tinygpt.py and the tokenizer in src/aicourse/bpe.py.
"""
from __future__ import annotations

import math
import time

import torch

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, estimate_loss, train_gpt
from aicourse.tinytext import CHARACTERS, OBJECTS, generate_stories, train_val_split


def prepare_data(n_stories: int = 2_000, vocab_size: int = 512, seed: int = 0):
    """Generate the corpus, train a tokenizer on the training part only, and encode both parts."""
    train_text, val_text = train_val_split(generate_stories(n_stories, seed))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, vocab_size)
    return tokenizer, torch.tensor(tokenizer.encode(train_text)), torch.tensor(tokenizer.encode(val_text))


def complete(model: GPT, tokenizer: BPETokenizer, prompt: str, max_new_tokens: int = 60,
             temperature: float = 0.8, seed: int = 0) -> str:
    """Continue a prompt, stopping at the end of the story."""
    device = next(model.parameters()).device
    tokens = torch.tensor([tokenizer.encode(prompt)], device=device)
    newline = tokenizer.encode("\n")[0]
    out = model.generate(tokens, max_new_tokens, temperature=temperature,
                         generator=torch.Generator().manual_seed(seed), stop_token=newline)
    return tokenizer.decode(out[0].tolist()).split("\n")[0]


@torch.no_grad()
def loss_by_position(model: GPT, data: torch.Tensor, batches: int = 20, seed: int = 0) -> torch.Tensor:
    """Mean loss at each position of the context window: (context,).

    Position 0 must predict its successor from a single token. Later positions
    have more context to use.
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    context = model.config.context
    total = torch.zeros(context)
    for _ in range(batches):
        starts = torch.randint(0, len(data) - context - 1, (32,), generator=generator)
        x = torch.stack([data[s:s + context] for s in starts])
        y = torch.stack([data[s + 1:s + context + 1] for s in starts])
        logits, _ = model(x)
        losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction="none")   # (batch, context)
        total += losses.mean(dim=0)
    return total / batches


def story_consistency(story: str) -> dict[str, bool]:
    """Check a generated story against the corpus's rules.

    name: only one character's name appears. pronoun: he/she matches that
    character. object: only one kind of object is mentioned.
    """
    words = story.replace(".", " ").split()
    pronoun_of = {name: pronoun for name, pronoun, _ in CHARACTERS}
    names = {w for w in words if w in pronoun_of}
    pronouns = {w for w in words if w in ("he", "she")}
    objects = {w for w in words if w in OBJECTS}
    one_name = len(names) == 1
    return {"name": one_name,
            "pronoun": one_name and pronouns <= {pronoun_of[next(iter(names))]},
            "object": len(objects) == 1}


def consistency_rates(model: GPT, tokenizer: BPETokenizer, n: int = 100, seed: int = 0) -> dict[str, float]:
    """Generate n stories from the opening words and report how often each rule holds."""
    openings = ["once there was a", "in a quiet"]
    results = [story_consistency(complete(model, tokenizer, openings[i % 2], max_new_tokens=70, seed=seed + i))
               for i in range(n)]
    return {key: sum(r[key] for r in results) / n for key in ("name", "pronoun", "object")}


def train_model(config: GPTConfig, train_data: torch.Tensor, val_data: torch.Tensor, steps: int,
                seed: int = 0) -> tuple[GPT, dict]:
    torch.manual_seed(seed)
    model = GPT(config)
    history = train_gpt(model, train_data, val_data, steps=steps, eval_every=max(1, steps // 4), seed=seed)
    return model, history


if __name__ == "__main__":
    tokenizer, train_data, val_data = prepare_data()
    print(f"{len(train_data):,} training tokens, {len(val_data):,} validation tokens, vocabulary {len(tokenizer)}")
    print(f"an untrained model's loss would be ln({len(tokenizer)}) = {math.log(len(tokenizer)):.2f}\n")

    # Train once, and at each evaluation point also measure the generated stories.
    checks: dict[int, dict[str, float]] = {}
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=len(tokenizer), context=64, n_layer=3, n_head=4, d_model=96))
    start = time.time()
    history = train_gpt(model, train_data, val_data, steps=2000, eval_every=500,
                        on_eval=lambda step, m: checks.__setitem__(step, consistency_rates(m, tokenizer)))
    print(f"{model.n_parameters():,} parameters, context 64, trained in {time.time() - start:.0f}s "
          "(including the consistency checks)")
    print(f"  {'step':>5} {'train loss':>11} {'val loss':>9} {'name':>6} {'pronoun':>8} {'object':>7}")
    for step, train_loss, val_loss in zip(history["step"], history["train_loss"], history["val_loss"]):
        rates = checks[step]
        print(f"  {step:>5} {train_loss:>11.3f} {val_loss:>9.3f} {rates['name']:>6.0%} "
              f"{rates['pronoun']:>8.0%} {rates['object']:>7.0%}")

    print("\nsamples:")
    for seed in range(3):
        print("  " + complete(model, tokenizer, "once there was a", seed=seed))

    by_position = loss_by_position(model, val_data)
    print(f"\nloss at context position 1: {by_position[0]:.2f}, position 8: {by_position[7]:.2f}, "
          f"position 64: {by_position[-1]:.2f}")

    short, _ = train_model(GPTConfig(len(tokenizer), 16, 3, 4, 96), train_data, val_data, 2000)
    rates = consistency_rates(short, tokenizer)
    print(f"\nthe same model with a context of 16 tokens: val loss {estimate_loss(short, val_data):.3f}, "
          f"name {rates['name']:.0%}, pronoun {rates['pronoun']:.0%}, object {rates['object']:.0%}")
