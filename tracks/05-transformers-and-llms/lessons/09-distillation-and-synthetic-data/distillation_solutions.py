"""Solutions for lesson 5.9.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/09-distillation-and-synthetic-data/distillation_solutions.py
"""
from __future__ import annotations

import torch

from aicourse.tinygpt import estimate_loss
from distillation import new_student, sample_stories, setup, story_ok, train_student


# 1. Diversity of a synthetic dataset ----------------------------------------------------------------------

def distinct_ngrams(stories: list[str], n: int = 3) -> float:
    """Distinct word n-grams divided by total word n-grams: a low value means repetitive data."""
    grams = [tuple(words[i:i + n]) for s in stories for words in [s.split()] for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def exact_duplicate_rate(stories: list[str]) -> float:
    return 1 - len(set(stories)) / len(stories)


# 2. Filtering and its price ------------------------------------------------------------------------------------

def filter_report(stories: list[str]) -> dict[str, float]:
    kept = [s for s in stories if story_ok(s)]
    return {"kept": len(kept) / len(stories), "distinct_before": distinct_ngrams(stories),
            "distinct_after": distinct_ngrams(kept)}


# 3. Model collapse: train on your own output, generation after generation -------------------------------------------

def collapse(generations: int = 3, n_stories: int = 400, steps: int = 600):
    """Each generation's student is trained on stories sampled from the previous one.
    Returns (generation, distinct 3-grams, valid rate, validation loss on real stories)."""
    teacher, tokenizer, few, val = setup()
    config = {"context": 64, "n_layer": 3, "n_head": 4, "d_model": 96}
    rows, model = [], teacher
    for generation in range(generations + 1):
        stories = sample_stories(model, tokenizer, n_stories, seed=generation)
        rows.append((generation, distinct_ngrams(stories), sum(map(story_ok, stories)) / n_stories,
                     estimate_loss(model, val)))
        data = torch.tensor(tokenizer.encode("\n".join(stories) + "\n"))
        model = new_student(len(tokenizer), config)
        train_student(model, data, steps=steps)
    return rows


# 4. How many tokens of teacher data does a student need? --------------------------------------------------------

def data_curve(sizes=(100, 400, 1500), steps: int = 1200):
    teacher, tokenizer, few, val = setup()
    rows = []
    for size in sizes:
        stories = sample_stories(teacher, tokenizer, size)
        student = new_student(len(tokenizer))
        train_student(student, torch.tensor(tokenizer.encode("\n".join(stories) + "\n")), steps=steps)
        rows.append((size, estimate_loss(student, val)))
    return rows


if __name__ == "__main__":
    teacher, tokenizer, _, _ = setup()
    for temperature in (0.8, 1.0, 1.3):
        stories = sample_stories(teacher, tokenizer, 400, temperature=temperature)
        print(f"temperature {temperature}: duplicates {exact_duplicate_rate(stories):.1%}, "
              f"distinct 3-grams {distinct_ngrams(stories):.3f}, {filter_report(stories)}")
    print("\nlearning curve on teacher data (val loss on real stories):")
    for size, loss in data_curve():
        print(f"  {size:>5} stories: {loss:.3f}")
    print("\nmodel collapse (generation, distinct 3-grams, valid, val loss on real stories):")
    for row in collapse():
        print("  ", row[0], f"{row[1]:.3f}", f"{row[2]:.0%}", f"{row[3]:.3f}")
