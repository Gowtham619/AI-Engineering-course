"""Solutions for lesson 5.6.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/06-decoding-and-sampling/decoding_solutions.py
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch

from aicourse.bpe import BPETokenizer
from decoding import NEG_INF, generate, next_logits, top_p_filter, train_story_model


# 1. Entropy: how uncertain is the model at this step? ---------------------------------------------------

def entropy(logits: torch.Tensor) -> float:
    """Entropy of the next-token distribution in nats. 0 means certain; ln(n) means uniform over n."""
    log_p = torch.log_softmax(logits, dim=-1)
    p = log_p.exp()
    return -(p * torch.where(p > 0, log_p, torch.zeros_like(log_p))).sum().item()


# 2. Min-p: a threshold relative to the top token ---------------------------------------------------------

def min_p_filter(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    """Keep tokens whose probability is at least min_p times the top token's probability."""
    p = torch.softmax(logits, dim=-1)
    return torch.where(p >= min_p * p.max(), logits, torch.full_like(logits, NEG_INF))


# 3. How many tokens survive? ------------------------------------------------------------------------------

def nucleus_size(logits: torch.Tensor, p: float) -> int:
    return int(torch.isfinite(top_p_filter(logits, p)).sum())


# 4. Force the output to be one of a fixed set of strings ---------------------------------------------------

def option_constraint(tokenizer: BPETokenizer, prompt_length: int, options: list[str],
                      stop: int) -> Callable[[list[int]], list[int]]:
    """An `allowed` function for `generate`: the continuation must spell out exactly one option, then stop.

    At each step, the permitted tokens are those that extend the text so far towards some option.
    """
    encoded = [tokenizer.encode(option) for option in options]

    def allowed(tokens: list[int]) -> list[int]:
        written = tokens[prompt_length:]
        matching = [option for option in encoded if option[:len(written)] == written]
        following = {option[len(written)] for option in matching if len(option) > len(written)}
        if any(len(option) == len(written) for option in matching):
            following.add(stop)                                   # a complete option may end here
        return sorted(following)

    return allowed


def constrained_answer(model, tokenizer: BPETokenizer, prompt: str, options: list[str], seed: int = 0,
                       temperature: float = 0.0) -> str:
    stop = tokenizer.encode("\n")[0]
    prompt_tokens = tokenizer.encode(prompt)
    longest = max(len(tokenizer.encode(option)) for option in options)
    tokens, _ = generate(model, prompt_tokens, longest + 1, temperature=temperature, seed=seed, stop=stop,
                         allowed=option_constraint(tokenizer, len(prompt_tokens), options, stop))
    return tokenizer.decode([t for t in tokens[len(prompt_tokens):] if t != stop])


if __name__ == "__main__":
    model, tokenizer = train_story_model()
    for prompt in ("once there was a", "once there was a fox", "mia the cat lived in a town. one day"):
        logits = next_logits(model, tokenizer.encode(prompt))
        print(f"after {prompt!r}: entropy {entropy(logits):.2f} nats (uniform over {math.exp(entropy(logits)):.1f} "
              f"tokens), nucleus at p=0.9 holds {nucleus_size(logits, 0.9)} tokens, "
              f"min-p 0.1 keeps {int(torch.isfinite(min_p_filter(logits, 0.1)).sum())}")

    prompt = "tom the dog lived in a farm. one day he found a red"
    print(f"\nunconstrained:  {tokenizer.decode(generate(model, tokenizer.encode(prompt), 1, temperature=0)[0][-1:])!r}")
    for options in ([" kite", " key"], [" banana", " shell"]):
        print(f"constrained to {options}: {constrained_answer(model, tokenizer, prompt, options)!r}")
