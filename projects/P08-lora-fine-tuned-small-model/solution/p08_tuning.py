"""P08 reference solution: instruction-tune a small model with LoRA, then preference-tune it with DPO.

    uv run --group dl python projects/P08-lora-fine-tuned-small-model/solution/p08_tuning.py

Stages, each evaluated on the same held-out instructions:
  base   the course GPT, pretrained on stories only
  sft    base + a LoRA adapter trained on an instruction dataset
  dpo    sft + DPO on pairs where one response follows the instruction and the other does not
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, train_gpt
import re

from aicourse.tinytext import (ANIMALS, CHARACTERS, COLOURS, ENDINGS, FEELINGS, FRIEND_ACTIONS, OBJECTS, PLACES,
                               generate_stories, train_val_split)

NAMES = [name for name, _, _ in CHARACTERS]
PRONOUN = {name: pronoun for name, pronoun, _ in CHARACTERS}
IGNORE = -100
CONTEXT = 112


# --- The instruction dataset ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Example:
    kind: str            # "qa" or "story"
    prompt: str
    response: str
    name: str            # the character the instruction is about
    animal: str


def words_of(text: str) -> list[str]:
    return text.replace(".", " ").split()


def story_facts(story: str) -> tuple[str, str, str | None, str | None]:
    words = words_of(story)
    name = next(w for w in words if w in PRONOUN)
    animal = next(w for w in words if w in ANIMALS)
    return name, animal, next((w for w in words if w in OBJECTS), None), next((w for w in words if w in PLACES), None)


def prompt_text(instruction: str) -> str:
    return f"instruction: {instruction} response:"


def make_examples(stories: list[str], seed: int = 0) -> list[Example]:
    """Half questions about a story, half requests to write one. Every response is checkable."""
    rng = random.Random(seed)
    examples = []
    for story in stories:
        name, animal, thing, place = story_facts(story)
        if rng.random() < 0.5:
            context = ". ".join(story.split(". ")[:2]) + "."
            options = [(f"who is the story about?", name)]
            if thing:
                options.append((f"what did {name} find?", thing))
            if place:
                options.append((f"where does {name} live?", place))
            question, answer = rng.choice(options)
            examples.append(Example("qa", prompt_text(f"{context} {question}"), " " + answer, name, animal))
        else:
            examples.append(Example("story", prompt_text(f"write a story about {name} the {animal}."),
                                    " " + story, name, animal))
    return examples


def encode_example(tokenizer: BPETokenizer, prompt: str, response: str) -> tuple[list[int], int]:
    """Token IDs of prompt + response + end marker, and the number of prompt tokens."""
    p = tokenizer.encode(prompt)
    return (p + tokenizer.encode(response) + tokenizer.encode("\n"))[:CONTEXT + 1], len(p)


def sft_batch(tokenizer: BPETokenizer, examples: list[Example]) -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs and targets with the loss on the response only, padded on the right."""
    rows = []
    for example in examples:
        ids, n_prompt = encode_example(tokenizer, example.prompt, example.response)
        targets = [IGNORE] * (n_prompt - 1) + ids[n_prompt:]
        rows.append((ids[:-1], targets))
    width = max(len(x) for x, _ in rows)
    return (torch.tensor([x + [0] * (width - len(x)) for x, _ in rows]),
            torch.tensor([y + [IGNORE] * (width - len(y)) for _, y in rows]))


# --- LoRA ------------------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float) -> None:
        super().__init__()
        self.base, self.scale = base, alpha / r
        base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T


def add_lora(model: GPT, r: int = 8, alpha: float = 16.0) -> GPT:
    """Freeze the model; adapt the four attention projections and both MLP layers of every block."""
    model.requires_grad_(False)
    for block in model.blocks:
        for parent, names in ((block.attention, ("query", "key", "value", "out")), (block.mlp, ("up", "down"))):
            for name in names:
                setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha))
    return model


def trainable(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def fine_tune(model: GPT, tokenizer: BPETokenizer, examples: list[Example], steps: int = 600, batch_size: int = 16,
              learning_rate: float = 3e-3, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(trainable(model), lr=learning_rate, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        model.train()
        loss = model(*sft_batch(tokenizer, rng.sample(examples, batch_size)))[1]
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trainable(model), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses


# --- Generation and checks -------------------------------------------------------------------------------------

@torch.no_grad()
def respond(model: GPT, tokenizer: BPETokenizer, prompts: list[str], max_new_tokens: int = 70,
            temperature: float = 0.0, seed: int = 0) -> list[str]:
    """One response per prompt, ending at the end marker. Prompts are grouped by length to batch them."""
    model.eval()
    newline = tokenizer.encode("\n")[0]
    generator = torch.Generator().manual_seed(seed)
    out: dict[int, str] = {}
    by_length: dict[int, list[int]] = {}
    encoded = [tokenizer.encode(p) for p in prompts]
    for i, ids in enumerate(encoded):
        by_length.setdefault(len(ids), []).append(i)
    for length, indices in by_length.items():
        tokens = torch.tensor([encoded[i] for i in indices])
        budget = min(max_new_tokens, CONTEXT - length)
        generated = model.generate(tokens, budget, temperature=temperature, generator=generator)
        for i, row in zip(indices, generated[:, length:].tolist()):
            text = tokenizer.decode(row)
            out[i] = text.split("\n")[0] if "\n" in text else text + "<unfinished>"
    return [out[i] for i in range(len(prompts))]


def qa_correct(example: Example, response: str) -> bool:
    words = words_of(response)
    return len(words) == 1 and words[0] == example.response.strip()


def _alternatives(options) -> str:
    return "(" + "|".join(re.escape(o) for o in options) + ")"


_SLOTS = {"name": _alternatives(PRONOUN), "animal": _alternatives(ANIMALS), "place": _alternatives(PLACES),
          "colour": _alternatives(COLOURS), "thing": _alternatives(OBJECTS), "feeling": _alternatives(FEELINGS),
          "action": _alternatives(FRIEND_ACTIONS), "pronoun": "(he|she)", "possessive": "(his|her)",
          "friend": _alternatives(ANIMALS)}
# The corpus's five sentences, in order, each with its alternative wordings (see aicourse/tinytext.py).
_TEMPLATES = [
    ["{name} the {animal} lived in a {place}", "once there was a {animal} named {name} who lived in a {place}",
     "in a quiet {place} lived {name} the {animal}"],
    ["one day {pronoun} found a {colour} {thing}", "one morning {pronoun} saw a {colour} {thing} under a tree",
     "while walking {pronoun} found a {colour} {thing} in the grass"],
    ["{name} was very {feeling}", "{pronoun} felt {feeling} and picked up the {thing}",
     "the {thing} made {name} feel {feeling}"],
    ["{pronoun} {action} {possessive} friend the {friend}", "{name} took the {colour} {thing} and {action} the {friend}"],
    [re.escape(ending[:-1]) for ending in ENDINGS],
]


def _pattern(template: str) -> re.Pattern:
    named = re.sub(r"\{(\w+)\}", lambda m: f"(?P<{m.group(1)}_{id(m)}>{_SLOTS[m.group(1)][1:-1]})", template)
    return re.compile(named + r"$")


_COMPILED = [[_pattern(t) if "{" in t else re.compile(t + "$") for t in group] for group in _TEMPLATES]


def parse_story(story: str) -> dict[str, set[str]] | None:
    """The slot values used by a story whose five sentences each match the corpus's patterns, or None."""
    sentences = [x.strip() for x in story.strip().split(".")]
    if len(sentences) != 6 or sentences[-1] != "":
        return None
    slots: dict[str, set[str]] = {}
    for sentence, patterns in zip(sentences[:5], _COMPILED):
        match = next((m for p in patterns if (m := p.match(sentence))), None)
        if match is None:
            return None
        for key, value in match.groupdict().items():
            slots.setdefault(key.rsplit("_", 1)[0], set()).add(value)
    return slots


def story_valid(story: str) -> bool:
    """Every sentence is well formed, in order, and the story is consistent: one name with its own
    pronoun and possessive, one object, one colour."""
    slots = parse_story(story)
    if slots is None or len(slots.get("name", ())) != 1:
        return False
    name = next(iter(slots["name"]))
    pronoun = PRONOUN[name]
    possessive = {"he": "his", "she": "her"}[pronoun]
    return (slots.get("pronoun", {pronoun}) == {pronoun} and slots.get("possessive", {possessive}) == {possessive}
            and len(slots.get("thing", ())) == 1 and len(slots.get("colour", ())) <= 1)


def follows_instruction(example: Example, story: str) -> bool:
    """A valid story about the requested character and animal."""
    slots = parse_story(story)
    return story_valid(story) and slots["name"] == {example.name} and slots["animal"] == {example.animal}


def evaluate(model: GPT, tokenizer: BPETokenizer, examples: list[Example], sampled_seeds: int = 2) -> dict[str, list[bool]]:
    """Per-example outcomes, so that two stages can be compared case by case.

    "follows" uses greedy decoding. "sampled" repeats the story requests at temperature 1 with fixed
    seeds, which is how a deployed model that samples behaves; every stage sees the same seeds.
    """
    qa = [e for e in examples if e.kind == "qa"]
    stories = [e for e in examples if e.kind == "story"]
    qa_out = respond(model, tokenizer, [e.prompt for e in qa], max_new_tokens=6)
    story_out = respond(model, tokenizer, [e.prompt for e in stories], max_new_tokens=75)
    sampled = [follows_instruction(e, r) for seed in range(sampled_seeds)
               for e, r in zip(stories, respond(model, tokenizer, [e.prompt for e in stories], 75, 1.0, 100 + seed))]
    return {"qa": [qa_correct(e, r) for e, r in zip(qa, qa_out)],
            "follows": [follows_instruction(e, r) for e, r in zip(stories, story_out)],
            "sampled": sampled,
            "valid": [story_valid(r) for r in story_out]}


# --- DPO -------------------------------------------------------------------------------------------------------------

def response_log_prob(model: GPT, tokenizer: BPETokenizer, prompts: list[str], responses: list[str]) -> torch.Tensor:
    rows, masks = [], []
    for prompt, response in zip(prompts, responses):
        ids, n_prompt = encode_example(tokenizer, prompt, response)
        rows.append(ids)
        masks.append([False] * n_prompt + [True] * (len(ids) - n_prompt))
    width = max(map(len, rows))
    tokens = torch.tensor([r + [0] * (width - len(r)) for r in rows])
    mask = torch.tensor([m + [False] * (width - len(m)) for m in masks])
    log_probs = torch.log_softmax(model(tokens[:, :-1])[0], dim=-1).gather(2, tokens[:, 1:, None]).squeeze(-1)
    return (log_probs * mask[:, 1:]).sum(dim=1)


@torch.no_grad()
def preference_pairs(model: GPT, tokenizer: BPETokenizer, examples: list[Example], samples: int = 4,
                     temperature: float = 1.0, seed: int = 0) -> list[tuple[str, str, str]]:
    """(prompt, chosen, rejected) for story instructions on which the model's samples disagree:
    at least one follows the instruction and at least one does not."""
    stories = [e for e in examples if e.kind == "story"]
    outputs = [respond(model, tokenizer, [e.prompt for e in stories], 75, temperature, seed + s) for s in range(samples)]
    pairs = []
    for i, example in enumerate(stories):
        candidates = [outputs[s][i] for s in range(samples)]
        good = [c for c in candidates if follows_instruction(example, c)]
        bad = [c for c in candidates if not follows_instruction(example, c) and "<unfinished>" not in c]
        if good and bad:
            pairs.append((example.prompt, good[0], bad[0]))
    return pairs


def train_dpo(policy: GPT, reference: GPT, tokenizer: BPETokenizer, pairs: list[tuple[str, str, str]],
              steps: int = 100, batch_size: int = 16, beta: float = 0.5, learning_rate: float = 1e-4,
              seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(trainable(policy), lr=learning_rate, weight_decay=0.0)
    reference.eval()
    losses = []
    for _ in range(steps):
        batch = rng.sample(pairs, min(batch_size, len(pairs)))
        prompts, chosen, rejected = ([b[i] for b in batch] for i in range(3))
        with torch.no_grad():
            ref_margin = (response_log_prob(reference, tokenizer, prompts, chosen)
                          - response_log_prob(reference, tokenizer, prompts, rejected))
        policy.train()
        margin = (response_log_prob(policy, tokenizer, prompts, chosen)
                  - response_log_prob(policy, tokenizer, prompts, rejected))
        loss = -F.logsigmoid(beta * (margin - ref_margin)).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trainable(policy), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses


# --- Statistics (lesson 5.12) ------------------------------------------------------------------------------------------

def wilson(outcomes: list[bool], z: float = 1.96) -> tuple[float, float]:
    n, p = len(outcomes), sum(outcomes) / len(outcomes)
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(a: list[bool], b: list[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# --- The pipeline -------------------------------------------------------------------------------------------------------

def build(pretrain_steps: int = 2500, n_stories: int = 2000, vocab_size: int = 512, n_train: int = 600,
          n_test: int = 300, config: dict | None = None):
    """The tokenizer, the pretrained base, and train and test instruction sets from stories the base never saw."""
    train_text, _ = train_val_split(generate_stories(n_stories))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, vocab_size)
    torch.manual_seed(0)
    base = GPT(GPTConfig(vocab_size=len(tokenizer), **(config or {"context": CONTEXT, "n_layer": 3, "n_head": 4,
                                                                   "d_model": 96})))
    train_gpt(base, torch.tensor(tokenizer.encode(train_text)), None, steps=pretrain_steps, eval_every=pretrain_steps)
    fresh = generate_stories(n_train + n_test, seed=1).strip().split("\n")
    return tokenizer, base, make_examples(fresh[:n_train], seed=0), make_examples(fresh[n_train:], seed=1)


def report(stage: str, outcomes: dict[str, list[bool]]) -> str:
    cells = []
    for key in ("qa", "follows", "sampled", "valid"):
        values = outcomes[key]
        low, high = wilson(values)
        cells.append(f"{sum(values) / len(values):>6.1%} [{low:.0%}-{high:.0%}]")
    return f"{stage:6} " + "  ".join(cells)


if __name__ == "__main__":
    start = time.time()
    tokenizer, base, train_examples, test_examples = build()
    n_qa = sum(e.kind == "qa" for e in test_examples)
    print(f"pretrained base: {base.n_parameters():,} parameters, {time.time() - start:.0f}s")
    print(f"instruction data: {len(train_examples)} training examples, {len(test_examples)} test "
          f"({n_qa} questions, {len(test_examples) - n_qa} story requests)")
    print(f"example: {train_examples[0].prompt!r} -> {train_examples[0].response[:60]!r}...\n")

    results = {"base": evaluate(base, tokenizer, test_examples)}
    sft = add_lora(copy.deepcopy(base))
    n_trainable = sum(p.numel() for p in trainable(sft))
    fine_tune(sft, tokenizer, train_examples)
    results["sft"] = evaluate(sft, tokenizer, test_examples)

    pairs = preference_pairs(sft, tokenizer, train_examples)
    dpo = copy.deepcopy(sft)
    losses = train_dpo(dpo, sft, tokenizer, pairs)
    results["dpo"] = evaluate(dpo, tokenizer, test_examples)

    print(f"LoRA adapter: {n_trainable:,} trainable parameters ({n_trainable / base.n_parameters():.1%} of the model)")
    print(f"DPO: {len(pairs)} preference pairs, loss {losses[0]:.3f} -> {sum(losses[-10:]) / 10:.3f}\n")
    print(f"{'stage':6} {'QA exact match':>18}  {'follows (greedy)':>18}  {'follows (sampled)':>18}  {'valid story':>18}")
    for stage, outcomes in results.items():
        print(report(stage, outcomes))
    for a, b in (("base", "sft"), ("sft", "dpo")):
        print(f"{a} -> {b}: McNemar p = QA {mcnemar(results[a]['qa'], results[b]['qa']):.2g}, "
              f"follows greedy {mcnemar(results[a]['follows'], results[b]['follows']):.2g}, "
              f"sampled {mcnemar(results[a]['sampled'], results[b]['sampled']):.2g}")

    example = [e for e in test_examples if e.kind == "story"][0]
    print(f"\nsampled at temperature 1, {example.prompt}")
    for stage, model in (("sft", sft), ("dpo", dpo)):
        for seed in range(3):
            text = respond(model, tokenizer, [example.prompt], 75, 1.0, 7 + seed)[0]
            print(f"  {stage} {'follows' if follows_instruction(example, text) else 'FAILS  '} {text[:110]}")
    print(f"\ntotal time {time.time() - start:.0f}s")
