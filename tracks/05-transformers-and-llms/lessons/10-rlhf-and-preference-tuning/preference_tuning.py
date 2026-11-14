"""Lesson 5.10: teach a model what people prefer, with a reward model, policy gradients and DPO.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/10-rlhf-and-preference-tuning/preference_tuning.py

The base model writes stories in which the character feels one of five things.
Our simulated annotators prefer stories in which the character is happy. The
task is to shift the model toward what they prefer without breaking its stories.
"""
from __future__ import annotations

import copy
import random

import torch
from torch import nn
from torch.nn import functional as F

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, train_gpt
from aicourse.tinytext import CHARACTERS, FEELINGS, OBJECTS, generate_stories, train_val_split

PREFERRED = "happy"


# --- Preferences ---------------------------------------------------------------------------------------

def is_happy(story: str) -> bool:
    return PREFERRED in story.replace(".", " ").split()


def annotator_prefers_first(a: str, b: str, rng: random.Random, noise: float = 0.1) -> bool:
    """A simulated human comparing two stories. Prefers the one with a happy character;
    is indifferent otherwise; and disagrees with their own rule some of the time."""
    score_a, score_b = is_happy(a), is_happy(b)
    first = rng.random() < 0.5 if score_a == score_b else score_a > score_b
    return first if rng.random() >= noise else not first


def make_comparisons(stories: list[str], n: int, seed: int = 0, noise: float = 0.1) -> list[tuple[str, str]]:
    """n pairs (preferred, rejected), as an annotation project would collect them."""
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        a, b = rng.sample(stories, 2)
        pairs.append((a, b) if annotator_prefers_first(a, b, rng, noise) else (b, a))
    return pairs


# --- Shared helpers ------------------------------------------------------------------------------------

def pad(sequences: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """(tokens, mask) with padding on the right; mask is True at real tokens."""
    width = max(len(s) for s in sequences)
    tokens = torch.tensor([s + [0] * (width - len(s)) for s in sequences])
    mask = torch.tensor([[True] * len(s) + [False] * (width - len(s)) for s in sequences])
    return tokens, mask


def sequence_log_prob(model: GPT, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum of log-probabilities of the tokens where `mask` is True, each given the tokens before it: (batch,).
    Position 0 has nothing before it and is never scored."""
    logits = model(tokens[:, :-1])[0]
    log_probs = torch.log_softmax(logits, dim=-1).gather(2, tokens[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (log_probs * mask[:, 1:]).sum(dim=1)


@torch.no_grad()
def sample_batch(model: GPT, newline: int, batch_size: int, generator: torch.Generator,
                 max_tokens: int = 62) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample stories, each starting from the end-of-story marker. Returns (tokens, mask);
    the mask covers each story up to and including its closing marker."""
    out = model.generate(torch.full((batch_size, 1), newline), max_tokens, generator=generator)
    ended = (out[:, 1:] == newline).int()
    after_end = (ended.cumsum(dim=1) - ended) > 0                    # positions after the first closing marker
    mask = torch.cat([torch.ones(batch_size, 1, dtype=torch.bool), ~after_end], dim=1)
    return out, mask


def decode_batch(tokenizer: BPETokenizer, tokens: torch.Tensor, mask: torch.Tensor) -> list[str]:
    return [tokenizer.decode([t for t, m in zip(row, keep) if m]).strip("\n").split("\n")[0]
            for row, keep in zip(tokens.tolist(), mask.tolist())]


# --- Stage 1: a reward model learned from comparisons ---------------------------------------------------------

class RewardModel(nn.Module):
    """Scores a story with one number. The body is a copy of the language model, so it starts
    with features that already understand the stories; a linear head reads the pooled state."""

    def __init__(self, base: GPT) -> None:
        super().__init__()
        self.body = copy.deepcopy(base)
        self.head = nn.Linear(base.config.d_model, 1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.body.hidden(tokens)
        weights = mask.unsqueeze(-1).float()
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
        return self.head(pooled).squeeze(-1)

    def score(self, tokenizer: BPETokenizer, stories: list[str]) -> torch.Tensor:
        tokens, mask = pad([tokenizer.encode(s)[:self.body.config.context] for s in stories])
        return self(tokens, mask)


def train_reward_model(model: RewardModel, tokenizer: BPETokenizer, comparisons: list[tuple[str, str]],
                       steps: int = 300, batch_size: int = 32, learning_rate: float = 1e-3, seed: int = 0) -> None:
    """The Bradley-Terry loss: the preferred story should score higher.
    P(a preferred to b) = sigmoid(r(a) - r(b)), and we maximize its log."""
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    for _ in range(steps):
        batch = rng.sample(comparisons, batch_size)
        better = model.score(tokenizer, [a for a, _ in batch])
        worse = model.score(tokenizer, [b for _, b in batch])
        loss = -F.logsigmoid(better - worse).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


@torch.no_grad()
def comparison_accuracy(model: RewardModel, tokenizer: BPETokenizer, comparisons: list[tuple[str, str]]) -> float:
    model.eval()
    better = model.score(tokenizer, [a for a, _ in comparisons])
    worse = model.score(tokenizer, [b for _, b in comparisons])
    return (better > worse).float().mean().item()


# --- Stage 2: tune the policy toward higher reward ---------------------------------------------------------------

def policy_gradient(policy: GPT, reference: GPT, reward_model: RewardModel, tokenizer: BPETokenizer, steps: int = 100,
                    batch_size: int = 32, kl_weight: float = 0.1, learning_rate: float = 3e-4, seed: int = 0) -> list[float]:
    """REINFORCE with a baseline and a penalty for drifting from the reference model.

    Sample stories, score them, and raise the probability of those that scored above the batch
    average. The penalty is log pi(story) - log pi_ref(story), whose average is the KL divergence
    between the two models. PPO, used in practice, is this idea with safeguards on the step size.
    """
    newline = tokenizer.encode("\n")[0]
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate, weight_decay=0.0)
    reward_model.eval()
    reference.eval()
    history = []
    for _ in range(steps):
        tokens, mask = sample_batch(policy, newline, batch_size, generator)
        with torch.no_grad():
            rewards = reward_model(tokens[:, 1:], mask[:, 1:])
            reference_log_prob = sequence_log_prob(reference, tokens, mask)
        policy.train()
        log_prob = sequence_log_prob(policy, tokens, mask)
        drift = log_prob.detach() - reference_log_prob                       # per-story estimate of the KL
        advantage = (rewards - kl_weight * drift)
        advantage = advantage - advantage.mean()                             # the baseline
        loss = -(advantage * log_prob).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        history.append(rewards.mean().item())
    return history


# --- The alternative: DPO, directly from the comparisons ------------------------------------------------------------

def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, reference_chosen: torch.Tensor,
             reference_rejected: torch.Tensor, beta: float = 2.0) -> torch.Tensor:
    """Direct preference optimization. All four inputs are log-probabilities of whole responses.

    Raise the policy's preference for the chosen response over the rejected one,
    measured relative to the reference model's preference.
    """
    margin = (policy_chosen - reference_chosen) - (policy_rejected - reference_rejected)
    return -F.logsigmoid(beta * margin).mean()


@torch.no_grad()
def make_dpo_pairs(model: GPT, tokenizer: BPETokenizer, stories: list[str], n_prompts: int, samples: int = 4,
                   seed: int = 0) -> list[tuple[str, str, str]]:
    """(prompt, chosen, rejected) triples, the form DPO needs: two responses to the same prompt.

    The prompt is the first two sentences of a story. The model writes several continuations.
    The annotator picks a pair they have a real preference between; prompts with no such pair are dropped.
    """
    newline = tokenizer.encode("\n")[0]
    generator = torch.Generator().manual_seed(seed)
    triples = []
    for story in stories[:n_prompts]:
        prompt = ". ".join(story.split(". ")[:2]) + "."
        tokens = torch.tensor([tokenizer.encode(prompt)] * samples)
        out = model.generate(tokens, 40, generator=generator)
        endings = [tokenizer.decode(row[tokens.shape[1]:]).split("\n")[0] for row in out.tolist()]
        liked = [e for e in endings if is_happy(e)]
        other = [e for e in endings if not is_happy(e)]
        if liked and other:
            triples.append((prompt, liked[0], other[0]))
    return triples


def encode_responses(tokenizer: BPETokenizer, prompts: list[str], responses: list[str],
                     context: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(tokens, mask) for prompt + response; the mask is True on the response and its end marker only."""
    end = tokenizer.encode("\n")
    rows, masks = [], []
    for prompt, response in zip(prompts, responses):
        p, r = tokenizer.encode(prompt), tokenizer.encode(response) + end
        rows.append((p + r)[:context])
        masks.append(([False] * len(p) + [True] * len(r))[:context])
    width = max(map(len, rows))
    return (torch.tensor([row + [0] * (width - len(row)) for row in rows]),
            torch.tensor([m + [False] * (width - len(m)) for m in masks]))


def train_dpo(policy: GPT, reference: GPT, tokenizer: BPETokenizer, triples: list[tuple[str, str, str]],
              steps: int = 150, batch_size: int = 32, beta: float = 2.0, learning_rate: float = 1e-4, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate, weight_decay=0.0)
    reference.eval()
    losses = []
    for _ in range(steps):
        batch = rng.sample(triples, min(batch_size, len(triples)))
        prompts = [p for p, _, _ in batch]
        chosen = encode_responses(tokenizer, prompts, [c for _, c, _ in batch], policy.config.context)
        rejected = encode_responses(tokenizer, prompts, [r for _, _, r in batch], policy.config.context)
        with torch.no_grad():
            reference_chosen = sequence_log_prob(reference, *chosen)
            reference_rejected = sequence_log_prob(reference, *rejected)
        policy.train()
        loss = dpo_loss(sequence_log_prob(policy, *chosen), sequence_log_prob(policy, *rejected),
                        reference_chosen, reference_rejected, beta)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses


# --- Measuring the result ---------------------------------------------------------------------------------------

def story_ok(story: str) -> bool:
    words = story.replace(".", " ").split()
    pronoun_of = {name: pronoun for name, pronoun, _ in CHARACTERS}
    names = {w for w in words if w in pronoun_of}
    pronouns = {w for w in words if w in ("he", "she")}
    return (len(names) == 1 and pronouns <= {pronoun_of[next(iter(names))]}
            and len({w for w in words if w in OBJECTS}) == 1 and story.rstrip().endswith("."))


@torch.no_grad()
def measure(model: GPT, tokenizer: BPETokenizer, n: int = 200, seed: int = 999) -> dict[str, float]:
    """Over n sampled stories: how many are happy, how many are still valid stories, and how many are distinct."""
    newline = tokenizer.encode("\n")[0]
    stories = decode_batch(tokenizer, *sample_batch(model, newline, n, torch.Generator().manual_seed(seed)))
    feelings = [next((w for w in s.replace(".", " ").split() if w in FEELINGS), None) for s in stories]
    return {"happy": sum(f == PREFERRED for f in feelings) / n, "valid": sum(map(story_ok, stories)) / n,
            "distinct": len(set(stories)) / n}


def setup(steps: int = 2000, n_stories: int = 2000, vocab_size: int = 512, config: dict | None = None):
    train_text, val_text = train_val_split(generate_stories(n_stories))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, vocab_size)
    torch.manual_seed(0)
    base = GPT(GPTConfig(vocab_size=len(tokenizer), **(config or {})))
    train_gpt(base, torch.tensor(tokenizer.encode(train_text)), None, steps=steps, eval_every=steps)
    return base, tokenizer, train_text.strip().split("\n"), val_text.strip().split("\n")


if __name__ == "__main__":
    base, tokenizer, train_stories, val_stories = setup()
    comparisons = make_comparisons(train_stories, 1000)
    held_out = make_comparisons(val_stories, 300, seed=1, noise=0.0)
    decisive = [(a, b) for a, b in held_out if is_happy(a) != is_happy(b)]

    torch.manual_seed(0)
    reward_model = RewardModel(base)
    before = comparison_accuracy(reward_model, tokenizer, decisive)
    train_reward_model(reward_model, tokenizer, comparisons)
    print(f"reward model: agreement with the annotators' rule on {len(decisive)} decisive held-out pairs: "
          f"{before:.0%} before training, {comparison_accuracy(reward_model, tokenizer, decisive):.0%} after")

    def show(label: str, model: GPT) -> None:
        m = measure(model, tokenizer)
        print(f"{label:44} {m['happy']:>6.0%} {m['valid']:>6.0%} {m['distinct']:>9.0%}")

    print(f"\n{'model':44} {'happy':>6} {'valid':>6} {'distinct':>9}")
    show("base model", base)
    for label, kl_weight in (("policy gradient, penalty 0.1", 0.1), ("policy gradient, no penalty", 0.0)):
        policy = copy.deepcopy(base)
        policy_gradient(policy, base, reward_model, tokenizer, steps=150, kl_weight=kl_weight)
        show(label, policy)
    triples = make_dpo_pairs(base, tokenizer, train_stories, n_prompts=600)
    print(f"\nDPO data: {len(triples)} prompts with a preferred and a rejected continuation, for example")
    print(f"  prompt:   {triples[0][0]}\n  chosen:   {triples[0][1]}\n  rejected: {triples[0][2]}")
    for label, beta in (("DPO, beta 2.0", 2.0), ("DPO, beta 0.5 (weaker tie to the reference)", 0.5)):
        policy = copy.deepcopy(base)
        train_dpo(policy, base, tokenizer, triples, beta=beta)
        show(label, policy)
