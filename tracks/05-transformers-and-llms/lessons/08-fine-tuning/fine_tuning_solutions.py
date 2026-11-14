"""Solutions for lesson 5.8.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/08-fine-tuning/fine_tuning_solutions.py
"""
from __future__ import annotations

import copy
import random

import torch

from aicourse.tinygpt import estimate_loss, get_batch
from fine_tuning import (accuracy, add_lora, count_parameters, encode_batch, fine_tune, make_dataset, pretrain)


# 1. Count before you build ------------------------------------------------------------------------------

def lora_parameters(d_in: int, d_out: int, r: int) -> int:
    """A is (r, d_in) and B is (d_out, r)."""
    return r * (d_in + d_out)


def lora_fraction(d_model: int, n_layer: int, r: int, layers_per_block: int, total_parameters: int) -> float:
    return n_layer * layers_per_block * lora_parameters(d_model, d_model, r) / total_parameters


# 2. Memory to fine-tune, roughly ----------------------------------------------------------------------------

def tuning_memory_gb(parameters: float, trainable_fraction: float, weight_bits: float = 16) -> float:
    """Weights, plus gradients and two Adam moments (32-bit each) for the trainable part only.
    Activations are extra and depend on batch size and sequence length."""
    weights = parameters * weight_bits / 8
    optimizer = parameters * trainable_fraction * 3 * 4
    return (weights + optimizer) / 1e9


# 3. The effect of rank ----------------------------------------------------------------------------------------

def rank_sweep(base, tokenizer, train, test, ranks=(1, 2, 4, 8, 16), steps: int = 400):
    rows = []
    for r in ranks:
        torch.manual_seed(0)
        model = add_lora(copy.deepcopy(base), r=r, alpha=2 * r)
        fine_tune(model, tokenizer, train, steps=steps, learning_rate=3e-3)
        rows.append((r, count_parameters(model)[0], accuracy(model, tokenizer, test)))
    return rows


# 4. Keep some of the old data in the mix ----------------------------------------------------------------------

def fine_tune_with_replay(model, tokenizer, examples, story_data: torch.Tensor, steps: int = 400,
                          replay_weight: float = 1.0, learning_rate: float = 1e-3, seed: int = 0) -> None:
    """Full fine-tuning in which every step also includes a batch of the original pretraining data."""
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    for _ in range(steps):
        model.train()
        x, y = encode_batch(tokenizer, rng.sample(examples, 16), model.config.context)
        old_x, old_y = get_batch(story_data, model.config.context, 16, generator)
        loss = model(x, y)[1] + replay_weight * model(old_x, old_y)[1]
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


if __name__ == "__main__":
    print(f"rank 8 on four 4096-wide layers in each of 32 blocks: "
          f"{32 * 4 * lora_parameters(4096, 4096, 8) / 1e6:.1f}M parameters, "
          f"{lora_fraction(4096, 32, 8, 4, 8e9):.2%} of an 8B model")
    print(f"memory to tune an 8B model: full {tuning_memory_gb(8e9, 1.0):.0f} GB, "
          f"LoRA {tuning_memory_gb(8e9, 0.001):.1f} GB, LoRA on 4-bit weights {tuning_memory_gb(8e9, 0.001, 4):.1f} GB")

    base, tokenizer, story_val, stories = pretrain()
    examples = make_dataset(stories)
    train, test = examples[:200], examples[300:500]

    print("\nrank sweep, 200 examples:")
    for r, trainable, score in rank_sweep(base, tokenizer, train, test):
        print(f"  rank {r:>2}: {trainable:>6,} trainable, accuracy {score:.1%}")

    print("\nwhat the loss covers:")
    for label, answer_only in (("answer only", True), ("whole sequence", False)):
        torch.manual_seed(0)
        model = add_lora(copy.deepcopy(base))
        fine_tune(model, tokenizer, train, learning_rate=3e-3, answer_only=answer_only)
        print(f"  {label:15} accuracy {accuracy(model, tokenizer, test):.1%}")

    print("\nfull fine-tuning with and without replay of the original data:")
    plain = copy.deepcopy(base)
    fine_tune(plain, tokenizer, train, learning_rate=1e-3)
    replayed = copy.deepcopy(base)
    from aicourse.tinytext import generate_stories, train_val_split
    story_train = torch.tensor(tokenizer.encode(train_val_split(generate_stories(2000))[0]))    # not the held-out part
    fine_tune_with_replay(replayed, tokenizer, train, story_train)
    for label, model in (("without replay", plain), ("with replay", replayed)):
        print(f"  {label:15} accuracy {accuracy(model, tokenizer, test):.1%}, story loss {estimate_loss(model, story_val):.3f}")
