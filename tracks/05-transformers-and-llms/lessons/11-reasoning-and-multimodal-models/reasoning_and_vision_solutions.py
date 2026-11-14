"""Solutions for lesson 5.11.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/11-reasoning-and-multimodal-models/reasoning_and_vision_solutions.py
"""
from __future__ import annotations

import random

from reasoning_and_vision import (EQUALS, SEP, fit_within, image_tokens, majority_accuracy, parity_example,
                                  parity_split, request_cost, self_consistency)


# 1. How many samples for a target accuracy? ---------------------------------------------------------------

def votes_needed(p: float, target: float, limit: int = 201) -> int | None:
    """The smallest odd number of votes whose majority reaches the target, or None if voting cannot get there."""
    if p <= 0.5:
        return 1 if p >= target else None
    return next((n for n in range(1, limit, 2) if majority_accuracy(p, n) >= target), None)


# 2. Voting when wrong answers do not agree ---------------------------------------------------------------------

def simulate_vote(p: float, n: int, wrong_options: int, trials: int = 4000, seed: int = 0) -> float:
    """Accuracy of the most common answer when a wrong sample picks one of `wrong_options` wrong answers at random."""
    rng = random.Random(seed)
    correct = 0
    for _ in range(trials):
        answers = ["right" if rng.random() < p else f"wrong{rng.randrange(wrong_options)}" for _ in range(n)]
        correct += self_consistency(answers)[0] == "right"
    return correct / trials


# 3. What does thinking cost? -------------------------------------------------------------------------------------

def thinking_multiplier(input_tokens: int, thinking_tokens: int, answer_tokens: int,
                        input_price: float = 3.0, output_price: float = 15.0) -> float:
    """Cost with thinking divided by cost without."""
    return (request_cost(input_tokens, thinking_tokens, answer_tokens, input_price, output_price)
            / request_cost(input_tokens, 0, answer_tokens, input_price, output_price))


# 4. Budget for images ----------------------------------------------------------------------------------------------

def images_that_fit(context_tokens: int, width: int, height: int, max_side: int = 1568, patch: int = 14,
                    reserve: int = 4000) -> int:
    """How many images of this size fit in a context window, after resizing, leaving room for text."""
    return (context_tokens - reserve) // image_tokens(*fit_within(width, height, max_side), patch)


# 5. Where does the scratchpad go wrong? --------------------------------------------------------------------------------

def scratchpad_errors(model, strings: list[list[int]]) -> dict[str, float]:
    """For a scratchpad model: how often the steps are all right, and how often the final answer
    matches the last step it wrote (whether or not that step was right)."""
    import torch

    n_bits = len(strings[0])
    out = model.generate(torch.tensor([bits + [SEP] for bits in strings]), n_bits + 2, temperature=0).tolist()
    steps_right = follows = 0
    for bits, row in zip(strings, out):
        truth = parity_example(bits, scratchpad=True)
        steps = row[n_bits + 1:2 * n_bits + 1]
        steps_right += steps == truth[n_bits + 1:2 * n_bits + 1]
        follows += row[2 * n_bits + 1] == EQUALS and row[2 * n_bits + 2] == steps[-1]
    return {"all steps right": steps_right / len(strings), "answer follows last step": follows / len(strings)}


if __name__ == "__main__":
    for p in (0.55, 0.7, 0.9):
        print(f"each answer right {p:.0%} of the time: {votes_needed(p, 0.99)} votes for 99%")
    print(f"at 40%: {votes_needed(0.4, 0.99)}")
    print(f"\np = 0.4, 15 votes: wrong answers agree -> {majority_accuracy(0.4, 15):.2f}; "
          f"wrong answers scattered over 20 options -> {simulate_vote(0.4, 15, 20):.2f}")
    print(f"\n2,000 input + 500 answer tokens: 8,000 thinking tokens multiply the cost by "
          f"{thinking_multiplier(2000, 8000, 500):.1f}")
    print(f"a 200,000-token context holds {images_that_fit(200_000, 4032, 3024)} phone photos "
          f"or {images_that_fit(200_000, 800, 600)} images of 800 x 600")

    from reasoning_and_vision import train_parity
    model, accuracy = train_parity(scratchpad=True, steps=300)          # deliberately undertrained
    _, test = parity_split(10)
    print(f"\nundertrained scratchpad model: accuracy {accuracy:.1%}, {scratchpad_errors(model, test)}")
