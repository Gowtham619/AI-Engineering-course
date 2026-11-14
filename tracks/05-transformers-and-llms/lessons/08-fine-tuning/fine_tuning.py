"""Lesson 5.8: fine-tune a pretrained GPT on an instruction task, fully and with LoRA.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/08-fine-tuning/fine_tuning.py

The base model is lesson 5.3's GPT, pretrained on stories. The new task is
answering questions about a story, in a format the base model has never seen.
"""
from __future__ import annotations

import copy
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, estimate_loss, train_gpt
from aicourse.tinytext import CHARACTERS, OBJECTS, PLACES, generate_stories, train_val_split

IGNORE = -100          # F.cross_entropy skips targets with this value
NAMES = [name for name, _, _ in CHARACTERS]


# --- The instruction dataset ---------------------------------------------------------------------------

def make_example(story: str, rng: random.Random) -> tuple[str, str] | None:
    """(prompt, answer) from one story, or None if the story lacks a needed fact.

    The prompt is the first two sentences of the story followed by a question.
    The answer is a single word that appears in the prompt.
    """
    sentences = story.split(". ")
    context = ". ".join(sentences[:2]) + "."
    words = context.replace(".", " ").split()
    name = next((w for w in words if w in NAMES), None)
    thing = next((w for w in words if w in OBJECTS), None)
    place = next((w for w in words if w in PLACES), None)
    if not (name and thing and place):
        return None
    question, answer = rng.choice([(f"who found the {thing}?", name), (f"what did {name} find?", thing),
                                   (f"where does {name} live?", place)])
    return f"{context} question: {question} answer:", " " + answer


def make_dataset(stories: list[str], seed: int = 0) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    return [example for story in stories if (example := make_example(story, rng))]


def encode_batch(tokenizer: BPETokenizer, examples: list[tuple[str, str]], context: int,
                 answer_only: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad examples into (inputs, targets). With `answer_only`, the loss is computed on the
    answer and the end marker only: the prompt is given, not something to learn to produce."""
    end = tokenizer.encode("\n")
    rows = []
    for prompt, answer in examples:
        p, a = tokenizer.encode(prompt), tokenizer.encode(answer) + end
        tokens = (p + a)[-(context + 1):]
        n_prompt = len(tokens) - len(a)
        targets = tokens[1:]
        if answer_only:
            targets = [IGNORE] * (n_prompt - 1) + targets[n_prompt - 1:]
        rows.append((tokens[:-1], targets))
    width = max(len(x) for x, _ in rows)
    x = torch.tensor([row + [0] * (width - len(row)) for row, _ in rows])          # padding is on the right,
    y = torch.tensor([row + [IGNORE] * (width - len(row)) for _, row in rows])     # where no real token sees it
    return x, y


# --- LoRA ----------------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update: W x + (alpha / r) B A x.

    A is (r, in) and B is (out, r). B starts at zero, so at first the layer
    computes exactly what the frozen layer did.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for parameter in base.parameters():
            parameter.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

    def merged(self) -> nn.Linear:
        """An ordinary linear layer with the update folded into its weight."""
        layer = copy.deepcopy(self.base)
        layer.weight.data += self.scale * (self.B @ self.A)
        return layer


ATTENTION_LAYERS = ("query", "key", "value", "out")


def add_lora(model: GPT, r: int = 8, alpha: float = 16.0, targets: tuple[str, ...] = ATTENTION_LAYERS) -> GPT:
    """Freeze the whole model, then wrap the named attention projections in every block with LoRA."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for block in model.blocks:
        for name in targets:
            setattr(block.attention, name, LoRALinear(getattr(block.attention, name), r, alpha))
    return model


def merge_lora(model: GPT) -> GPT:
    """Fold every adapter into its base layer. The model computes the same function with no extra cost."""
    for block in model.blocks:
        for name, layer in list(block.attention.named_children()):
            if isinstance(layer, LoRALinear):
                setattr(block.attention, name, layer.merged())
    return model


def lora_state(model: GPT) -> dict[str, torch.Tensor]:
    """Only the adapter weights: what you would save and ship."""
    return {name: value for name, value in model.state_dict().items() if name.endswith((".A", ".B"))}


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total)."""
    return (sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters()))


# --- Training and evaluation ------------------------------------------------------------------------------

def fine_tune(model: GPT, tokenizer: BPETokenizer, examples: list[tuple[str, str]], steps: int = 400,
              batch_size: int = 16, learning_rate: float = 1e-3, answer_only: bool = True, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        model.train()
        x, y = encode_batch(tokenizer, rng.sample(examples, min(batch_size, len(examples))),
                            model.config.context, answer_only)
        loss = model(x, y)[1]
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def accuracy(model: GPT, tokenizer: BPETokenizer, examples: list[tuple[str, str]]) -> float:
    """Exact match: greedy-decode after the prompt and compare the first word with the answer."""
    model.eval()
    stop = tokenizer.encode("\n")[0]
    correct = 0
    for prompt, answer in examples:
        tokens = torch.tensor([tokenizer.encode(prompt)[-model.config.context + 4:]])
        out = model.generate(tokens, 4, temperature=0, stop_token=stop)
        words = tokenizer.decode(out[0, tokens.shape[1]:].tolist()).split()
        correct += bool(words) and words[0] == answer.strip()
    return correct / len(examples)


def pretrain(steps: int = 2000, n_stories: int = 2000, vocab_size: int = 512, config: dict | None = None):
    """The base model, its tokenizer, held-out story tokens, and stories it has never seen for the new task."""
    train_text, val_text = train_val_split(generate_stories(n_stories))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, vocab_size)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=len(tokenizer), **(config or {})))
    train_gpt(model, torch.tensor(tokenizer.encode(train_text)), None, steps=steps, eval_every=steps)
    task_stories = generate_stories(700, seed=1).strip().split("\n")
    return model, tokenizer, torch.tensor(tokenizer.encode(val_text)), task_stories


if __name__ == "__main__":
    base, tokenizer, story_val, task_stories = pretrain()
    examples = make_dataset(task_stories)
    test_examples = examples[300:500]
    prompt, answer = examples[0]
    print(f"example prompt: {prompt!r}\nexample answer: {answer!r}\n")

    def scratch() -> GPT:
        torch.manual_seed(1)
        return GPT(base.config)

    # LoRA trains few, freshly initialized weights and wants a higher learning rate than full fine-tuning.
    methods = [("from scratch on the task", scratch, 1e-3),
               ("full fine-tuning", lambda: copy.deepcopy(base), 1e-3),
               ("LoRA, rank 8", lambda: add_lora(copy.deepcopy(base)), 3e-3)]
    print(f"{'training examples':>17}  {'method':26} {'trainable':>10} {'task accuracy':>14} {'story loss':>11}")
    print(f"{0:>17}  {'base model, no tuning':26} {0:>10} {accuracy(base, tokenizer, test_examples):>14.1%} "
          f"{estimate_loss(base, story_val):>11.3f}")
    for n in (50, 200):
        for label, build, learning_rate in methods:
            model = build()
            trainable, total = count_parameters(model)
            fine_tune(model, tokenizer, examples[:n], learning_rate=learning_rate)
            print(f"{n:>17}  {label:26} {trainable:>10,} {accuracy(model, tokenizer, test_examples):>14.1%} "
                  f"{estimate_loss(model, story_val):>11.3f}")

    adapter = lora_state(model)                     # `model` is the last run: LoRA on 200 examples
    size = sum(v.numel() for v in adapter.values())
    print(f"\nthe LoRA adapter is {size:,} numbers, {size / total:.1%} of the model")
    before = accuracy(model, tokenizer, test_examples)
    merged = merge_lora(model)
    print(f"accuracy before merging {before:.1%}, after merging {accuracy(merged, tokenizer, test_examples):.1%}, "
          f"parameters after merging {count_parameters(merged)[1]:,}")
