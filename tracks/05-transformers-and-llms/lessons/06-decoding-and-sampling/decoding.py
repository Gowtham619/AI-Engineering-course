"""Lesson 5.6: turning a model's probabilities into text.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/06-decoding-and-sampling/decoding.py

Every function here works on a 1-D tensor of logits, one score per token in
the vocabulary, or on a model that produces them.
"""
from __future__ import annotations

from collections.abc import Callable

import torch

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, train_gpt
from aicourse.tinytext import CHARACTERS, OBJECTS, generate_stories, train_val_split

NEG_INF = float("-inf")


# --- Reshaping the distribution --------------------------------------------------------------------

def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide the logits. Below 1 sharpens the distribution, above 1 flattens it."""
    if temperature <= 0:
        raise ValueError("temperature must be positive; use greedy decoding for 0")
    return logits / temperature


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k highest-scoring tokens; remove the rest."""
    keep = logits.topk(min(k, len(logits))).indices
    out = torch.full_like(logits, NEG_INF)
    out[keep] = logits[keep]
    return out


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep the smallest set of top tokens whose probabilities sum to at least p."""
    ordered, order = logits.sort(descending=True)
    cumulative = torch.softmax(ordered, dim=-1).cumsum(dim=-1)
    # A token is kept if the probability mass *before* it is still below p. The top token always is.
    keep = (cumulative - torch.softmax(ordered, dim=-1)) < p
    out = torch.full_like(logits, NEG_INF)
    out[order[keep]] = logits[order[keep]]
    return out


def repetition_penalty(logits: torch.Tensor, previous: list[int], penalty: float) -> torch.Tensor:
    """Make tokens that have already appeared less likely. A penalty of 1 does nothing."""
    out = logits.clone()
    seen = torch.tensor(sorted(set(previous)), dtype=torch.long)
    if len(seen):
        # Dividing a positive logit, or multiplying a negative one, both lower it.
        out[seen] = torch.where(out[seen] > 0, out[seen] / penalty, out[seen] * penalty)
    return out


def allow_only(logits: torch.Tensor, allowed: list[int]) -> torch.Tensor:
    """Constrained decoding in one step: every token outside `allowed` becomes impossible."""
    out = torch.full_like(logits, NEG_INF)
    out[allowed] = logits[allowed]
    return out


# --- Decoding loops ---------------------------------------------------------------------------------

@torch.no_grad()
def next_logits(model, tokens: list[int]) -> torch.Tensor:
    model.eval()
    return model(torch.tensor([tokens[-model.config.context:]]))[0][0, -1]


def generate(model: GPT, tokens: list[int], max_new_tokens: int, *, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None, penalty: float = 1.0,
             allowed: Callable[[list[int]], list[int] | None] | None = None, stop: int | None = None,
             seed: int = 0) -> tuple[list[int], float]:
    """Sample a continuation. Returns (all tokens, log-probability of the new tokens under the model).

    The order of the steps is the conventional one: constraints and penalties,
    then temperature, then top-k and top-p, then sample. `temperature=0` is greedy.
    `allowed(tokens)` may return the token IDs permitted next, or None for no constraint.
    """
    generator = torch.Generator().manual_seed(seed)
    tokens, log_probability = list(tokens), 0.0
    for _ in range(max_new_tokens):
        raw = next_logits(model, tokens)
        logits = raw
        if allowed is not None and (permitted := allowed(tokens)) is not None:
            logits = allow_only(logits, permitted)
        if penalty != 1.0:
            logits = repetition_penalty(logits, tokens, penalty)
        if temperature == 0:
            choice = int(logits.argmax())
        else:
            logits = apply_temperature(logits, temperature)
            if top_k is not None:
                logits = top_k_filter(logits, top_k)
            if top_p is not None:
                logits = top_p_filter(logits, top_p)
            choice = int(torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator))
        log_probability += torch.log_softmax(raw, dim=-1)[choice].item()
        tokens.append(choice)
        if choice == stop:
            break
    return tokens, log_probability


def beam_search(model: GPT, tokens: list[int], max_new_tokens: int, width: int = 4,
                stop: int | None = None) -> tuple[list[int], float]:
    """Keep the `width` most probable partial sequences at every step; return the best finished one."""
    beams: list[tuple[list[int], float, bool]] = [(list(tokens), 0.0, False)]
    for _ in range(max_new_tokens):
        candidates: list[tuple[list[int], float, bool]] = []
        for sequence, score, done in beams:
            if done:
                candidates.append((sequence, score, True))
                continue
            log_probabilities = torch.log_softmax(next_logits(model, sequence), dim=-1)
            best = log_probabilities.topk(width)
            for value, index in zip(best.values.tolist(), best.indices.tolist()):
                candidates.append((sequence + [index], score + value, index == stop))
        beams = sorted(candidates, key=lambda beam: -beam[1])[:width]
        if all(done for _, _, done in beams):
            break
    sequence, score, _ = beams[0]
    return sequence, score


def choose(model: GPT, tokenizer: BPETokenizer, prompt: str, options: list[str]) -> dict[str, float]:
    """Constrained decoding as classification: the probability of each option as the continuation,
    renormalized over the options. The model cannot answer anything else."""
    prompt_tokens = tokenizer.encode(prompt)
    scores = []
    for option in options:
        tokens, score = list(prompt_tokens), 0.0
        for token in tokenizer.encode(option):
            score += torch.log_softmax(next_logits(model, tokens), dim=-1)[token].item()
            tokens.append(token)
        scores.append(score)
    probabilities = torch.softmax(torch.tensor(scores), dim=-1).tolist()
    return dict(zip(options, probabilities))


class ToyModel:
    """A stand-in model whose next-token probabilities depend only on the last token.
    Enough to work decoding examples by hand."""

    def __init__(self, table: dict[int, list[float]], context: int = 64) -> None:
        self.table = {token: torch.tensor(row).log() for token, row in table.items()}
        self.config = GPTConfig(vocab_size=len(next(iter(table.values()))), context=context)

    def eval(self) -> ToyModel:
        return self

    def __call__(self, tokens: torch.Tensor):
        return torch.stack([self.table[int(t)] for t in tokens[0]]).unsqueeze(0), None


# Tokens: 0 start, 1 "A", 2 "B", 3 "C", 4 "D", 5 end. After the start, A is the likeliest
# single token, but everything after A is a coin toss, while B is followed by C almost surely.
TOY = ToyModel({0: [0, .5, .4, .1, 0, 0], 1: [0, 0, 0, .5, .5, 0], 2: [0, 0, 0, .9, .1, 0],
                3: [0, 0, 0, 0, 0, 1], 4: [0, 0, 0, 0, 0, 1], 5: [0, 0, 0, 0, 0, 1]})


# --- Measuring the output ----------------------------------------------------------------------------

def story_ok(story: str) -> bool:
    """Does a story keep one name, the matching pronoun and one object, and finish?"""
    words = story.replace(".", " ").split()
    pronoun_of = {name: pronoun for name, pronoun, _ in CHARACTERS}
    names = {w for w in words if w in pronoun_of}
    pronouns = {w for w in words if w in ("he", "she")}
    objects = {w for w in words if w in OBJECTS}
    return (len(names) == 1 and pronouns <= {pronoun_of[next(iter(names))]} and len(objects) == 1
            and story.rstrip().endswith("."))


def evaluate_settings(model: GPT, tokenizer: BPETokenizer, n: int = 50, prompt: str = "once there was a",
                      **settings) -> dict[str, float]:
    """Generate n stories with the given settings. Reports quality, diversity and mean log-probability."""
    newline = tokenizer.encode("\n")[0]
    prompt_tokens = tokenizer.encode(prompt)
    stories, scores = [], []
    for seed in range(n):
        tokens, score = generate(model, prompt_tokens, 70, stop=newline, seed=seed, **settings)
        stories.append(tokenizer.decode(tokens).split("\n")[0])
        scores.append(score / (len(tokens) - len(prompt_tokens)))
    return {"valid": sum(map(story_ok, stories)) / n, "distinct": len(set(stories)) / n,
            "log_prob_per_token": sum(scores) / n}


def train_story_model(steps: int = 2000, n_stories: int = 2000, vocab_size: int = 512,
                      config: dict | None = None) -> tuple[GPT, BPETokenizer]:
    train_text, _ = train_val_split(generate_stories(n_stories))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, vocab_size)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=len(tokenizer), **(config or {})))
    train_gpt(model, torch.tensor(tokenizer.encode(train_text)), None, steps=steps, eval_every=steps)
    return model, tokenizer


if __name__ == "__main__":
    model, tokenizer = train_story_model()
    newline = tokenizer.encode("\n")[0]

    print(f"{'settings':30} {'valid':>6} {'distinct':>9} {'log-prob per token':>19}")
    runs = [("greedy (temperature 0)", {"temperature": 0}), ("temperature 0.5", {"temperature": 0.5}),
            ("temperature 0.8", {"temperature": 0.8}), ("temperature 1.0", {"temperature": 1.0}),
            ("temperature 1.5", {"temperature": 1.5}), ("temperature 2.0", {"temperature": 2.0}),
            ("temperature 1.5, top-k 5", {"temperature": 1.5, "top_k": 5}),
            ("temperature 1.5, top-p 0.9", {"temperature": 1.5, "top_p": 0.9}),
            ("temperature 2.0, top-p 0.9", {"temperature": 2.0, "top_p": 0.9})]
    for label, settings in runs:
        result = evaluate_settings(model, tokenizer, **settings)
        print(f"{label:30} {result['valid']:>6.0%} {result['distinct']:>9.0%} {result['log_prob_per_token']:>19.3f}")

    import math
    print("\ntoy model, probability of the whole sequence:")
    for label, (tokens, score) in (("greedy", generate(TOY, [0], 3, temperature=0, stop=5)),
                                   ("beam 2", beam_search(TOY, [0], 3, width=2, stop=5))):
        print(f"  {label}: tokens {tokens}, probability {math.exp(score):.2f}")

    prompt = tokenizer.encode("once there was a")
    print(f"\n{'method':12} {'log-probability':>16}  story")
    for label, (tokens, score) in (("greedy", generate(model, prompt, 70, temperature=0, stop=newline)),
                                   ("beam 4", beam_search(model, prompt, 70, width=4, stop=newline)),
                                   ("sample", generate(model, prompt, 70, temperature=1.0, stop=newline))):
        print(f"{label:12} {score:>16.2f}  {tokenizer.decode(tokens).strip()[:88]}...")

    sample = tokenizer.decode(generate(model, tokenizer.encode("once there was a"), 12, temperature=2.0, seed=3)[0])
    print(f"\ntemperature 2.0, no filter: {sample!r}")

    print("\nconstrained choice after 'mia the cat lived in a town. one day':")
    for option, p in choose(model, tokenizer, "mia the cat lived in a town. one day", [" she", " he", " they"]).items():
        print(f"  {option!r}: {p:.3f}")
