"""Solutions for lesson 5.10.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/10-rlhf-and-preference-tuning/preference_tuning_solutions.py
"""
from __future__ import annotations

import copy
import math
import random

import torch

from preference_tuning import (RewardModel, annotator_prefers_first, decode_batch, is_happy, make_comparisons,
                               measure, policy_gradient, sample_batch, sequence_log_prob, setup, train_reward_model)


# 1. The model behind pairwise comparisons -------------------------------------------------------------------

def preference_probability(reward_a: float, reward_b: float) -> float:
    """Bradley-Terry: the probability that a is preferred to b is the sigmoid of the reward difference."""
    return 1 / (1 + math.exp(-(reward_a - reward_b)))


# 2. How much do annotators agree with each other? -----------------------------------------------------------------

def annotator_agreement(stories: list[str], n: int = 2000, noise: float = 0.1, seed: int = 0) -> float:
    """Two annotators label the same decisive pairs independently. Their agreement rate is a
    ceiling: a reward model cannot be expected to agree with noisy labels more than they agree with each other."""
    rng = random.Random(seed)
    agree = total = 0
    while total < n:
        a, b = rng.sample(stories, 2)
        if is_happy(a) == is_happy(b):
            continue
        agree += annotator_prefers_first(a, b, rng, noise) == annotator_prefers_first(a, b, rng, noise)
        total += 1
    return agree / n


# 3. How far has the policy moved? ------------------------------------------------------------------------------------

@torch.no_grad()
def kl_from_reference(policy, reference, tokenizer, n: int = 100, seed: int = 0) -> float:
    """Monte-Carlo estimate of KL(policy || reference) per story: sample from the policy and
    average log pi(story) - log pi_ref(story)."""
    newline = tokenizer.encode("\n")[0]
    tokens, mask = sample_batch(policy, newline, n, torch.Generator().manual_seed(seed))
    policy.eval()
    return (sequence_log_prob(policy, tokens, mask) - sequence_log_prob(reference, tokens, mask)).mean().item()


# 4. Sweep the penalty ---------------------------------------------------------------------------------------------------

def penalty_sweep(base, reward_model, tokenizer, weights=(0.0, 0.03, 0.1, 0.3, 1.0), steps: int = 150):
    rows = []
    for weight in weights:
        policy = copy.deepcopy(base)
        policy_gradient(policy, base, reward_model, tokenizer, steps=steps, kl_weight=weight)
        rows.append((weight, measure(policy, tokenizer), kl_from_reference(policy, base, tokenizer), policy))
    return rows


if __name__ == "__main__":
    print(f"reward difference 0 -> {preference_probability(1, 1):.2f}, 1 -> {preference_probability(2, 1):.2f}, "
          f"3 -> {preference_probability(4, 1):.2f}")
    base, tokenizer, train_stories, _ = setup()
    print(f"two annotators with 10% noise agree on {annotator_agreement(train_stories):.1%} of decisive pairs")

    torch.manual_seed(0)
    reward_model = RewardModel(base)
    train_reward_model(reward_model, tokenizer, make_comparisons(train_stories, 1000))
    newline = tokenizer.encode("\n")[0]
    print(f"\n{'penalty':>8} {'happy':>6} {'valid':>6} {'KL from base':>13}   a sample")
    for weight, m, kl, policy in penalty_sweep(base, reward_model, tokenizer):
        sample = decode_batch(tokenizer, *sample_batch(policy, newline, 1, torch.Generator().manual_seed(5)))[0]
        print(f"{weight:>8} {m['happy']:>6.0%} {m['valid']:>6.0%} {kl:>13.1f}   {sample[:95]}")
