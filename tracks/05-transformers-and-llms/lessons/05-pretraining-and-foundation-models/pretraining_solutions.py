"""Solutions for lesson 5.5.

    uv run python tracks/05-transformers-and-llms/lessons/05-pretraining-and-foundation-models/pretraining_solutions.py
"""
from __future__ import annotations

import hashlib
import math

from pretraining import jaccard, shingles, training_flops


# 1. Spend a compute budget ------------------------------------------------------------------------

def compute_optimal_model(budget_flops: float, tokens_per_parameter: float = 20.0) -> tuple[float, float]:
    """(parameters, tokens) that spend the budget with tokens = ratio x parameters.

    budget = 6 N D and D = r N, so N = sqrt(budget / (6 r)).
    """
    parameters = math.sqrt(budget_flops / (6 * tokens_per_parameter))
    return parameters, tokens_per_parameter * parameters


# 2. Is a model over- or under-trained for its size? ---------------------------------------------------

def tokens_per_parameter(parameters: float, tokens: float) -> float:
    return tokens / parameters


# 3. MinHash: near-duplicate detection without comparing every pair of shingle sets ----------------------

def _hash(seed: int, shingle: tuple[str, ...]) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{' '.join(shingle)}".encode(), digest_size=8).digest(), "big")


def minhash(text: str, n_hashes: int = 64, k: int = 5) -> list[int]:
    """A fixed-length signature: for each of n hash functions, the smallest hash over the text's shingles."""
    items = shingles(text, k)
    return [min(_hash(seed, s) for s in items) for seed in range(n_hashes)]


def estimated_jaccard(a: list[int], b: list[int]) -> float:
    """The fraction of positions at which two signatures agree estimates the Jaccard similarity."""
    return sum(x == y for x, y in zip(a, b)) / len(a)


# 4. How much text is that? ----------------------------------------------------------------------------

def corpus_scale(tokens: float, words_per_token: float = 0.75, words_per_book: float = 90_000,
                 words_per_minute: float = 250) -> dict[str, float]:
    words = tokens * words_per_token
    return {"words": words, "books": words / words_per_book,
            "reading_years": words / words_per_minute / 60 / 24 / 365}


# 5. Epochs on a small corpus --------------------------------------------------------------------------

def epochs(steps: int, batch_size: int, context: int, corpus_tokens: int) -> float:
    """How many times training passes over the corpus."""
    return steps * batch_size * context / corpus_tokens


if __name__ == "__main__":
    for budget in (1e18, 1e21, 1e24):
        n, d = compute_optimal_model(budget)
        assert math.isclose(training_flops(n, d), budget)
        print(f"budget {budget:.0e} FLOPs -> {n:.3g} parameters trained on {d:.3g} tokens")

    for name, n, d in (("GPT-3", 175e9, 300e9), ("a 70B open model", 70e9, 15e12)):
        print(f"{name}: {tokens_per_parameter(n, d):.1f} tokens per parameter")

    a = "the transformer replaced recurrence with attention which lets every token read every other token in one step"
    b = a + " and that made training on large corpora practical"
    print(f"\ntrue Jaccard {jaccard(shingles(a), shingles(b)):.2f}, "
          f"MinHash estimate {estimated_jaccard(minhash(a), minhash(b)):.2f}")

    scale = corpus_scale(15e12)
    print(f"\n15 trillion tokens is about {scale['books']:,.0f} books, or {scale['reading_years']:,.0f} years of reading")
    print(f"lesson 5.3 made {epochs(2000, 32, 64, 87_313):.0f} passes over its corpus")
