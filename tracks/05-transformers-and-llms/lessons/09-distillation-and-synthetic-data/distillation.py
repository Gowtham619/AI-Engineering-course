"""Lesson 5.9: teach a small model with a large one.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/09-distillation-and-synthetic-data/distillation.py

A teacher GPT has seen 1,800 stories. A student five times smaller has only
150. The student can learn from the teacher in two ways: by matching the
teacher's probabilities, and by training on stories the teacher writes.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, estimate_loss, get_batch, learning_rate_at, train_gpt
from aicourse.tinytext import CHARACTERS, OBJECTS, generate_stories, train_val_split

STUDENT = dict(context=64, n_layer=2, n_head=2, d_model=48)


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """KL divergence from the teacher's softened distribution to the student's, scaled by T squared.

    Softening (dividing logits by T > 1) raises the small probabilities, which
    is where the teacher's knowledge about near-misses lives. The T-squared
    factor keeps the gradient the same size as the hard-label loss.
    """
    student = F.log_softmax(student_logits / temperature, dim=-1)
    teacher = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(student.flatten(0, -2), teacher.flatten(0, -2), reduction="batchmean") * temperature ** 2


def train_student(student: GPT, data: torch.Tensor, steps: int, teacher: GPT | None = None, alpha: float = 0.5,
                  temperature: float = 2.0, batch_size: int = 32, learning_rate: float = 3e-3, seed: int = 0) -> None:
    """Next-token training. With a teacher, the loss is
    alpha x (hard-label cross-entropy) + (1 - alpha) x (distillation loss)."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=0.01)
    if teacher is not None:
        teacher.eval()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(step, steps, learning_rate, min(100, steps // 10 + 1))
        student.train()
        x, y = get_batch(data, student.config.context, batch_size, generator)
        logits, loss = student(x, y)
        if teacher is not None:
            with torch.no_grad():
                teacher_logits = teacher(x)[0]
            loss = alpha * loss + (1 - alpha) * distillation_loss(logits, teacher_logits, temperature)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()


@torch.no_grad()
def sample_stories(model: GPT, tokenizer: BPETokenizer, n: int, temperature: float = 1.0, seed: int = 0,
                   batch_size: int = 64) -> list[str]:
    """Synthetic data: at least n complete stories written by the model."""
    newline = tokenizer.encode("\n")[0]
    generator = torch.Generator().manual_seed(seed)
    stories: list[str] = []
    while len(stories) < n:
        start = torch.full((batch_size, 1), newline)
        out = model.generate(start, 150, temperature=temperature, generator=generator)
        for row in out.tolist():
            pieces = tokenizer.decode(row).split("\n")
            stories.extend(piece for piece in pieces[1:-1] if piece)       # drop the unfinished last piece
    return stories[:n]


def story_ok(story: str) -> bool:
    """One name, the matching pronoun, one object, and a proper ending."""
    words = story.replace(".", " ").split()
    pronoun_of = {name: pronoun for name, pronoun, _ in CHARACTERS}
    names = {w for w in words if w in pronoun_of}
    pronouns = {w for w in words if w in ("he", "she")}
    return (len(names) == 1 and pronouns <= {pronoun_of[next(iter(names))]}
            and len({w for w in words if w in OBJECTS}) == 1 and story.rstrip().endswith("."))


def valid_rate(model: GPT, tokenizer: BPETokenizer, n: int = 100) -> float:
    return sum(map(story_ok, sample_stories(model, tokenizer, n, temperature=0.8, seed=123))) / n


def setup(teacher_steps: int = 2000, n_stories: int = 2000, few: int = 150, vocab_size: int = 512,
          teacher_config: dict | None = None):
    """A teacher trained on everything, the small real dataset the student is allowed, and held-out data."""
    train_text, val_text = train_val_split(generate_stories(n_stories))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, vocab_size)
    encode = lambda text: torch.tensor(tokenizer.encode(text))
    torch.manual_seed(0)
    teacher = GPT(GPTConfig(vocab_size=len(tokenizer), **(teacher_config or {})))
    train_gpt(teacher, encode(train_text), None, steps=teacher_steps, eval_every=teacher_steps)
    few_text = "\n".join(train_text.split("\n")[:few]) + "\n"
    return teacher, tokenizer, encode(few_text), encode(val_text)


def new_student(vocab_size: int, config: dict | None = None) -> GPT:
    torch.manual_seed(1)
    return GPT(GPTConfig(vocab_size=vocab_size, **(config or STUDENT)))


if __name__ == "__main__":
    teacher, tokenizer, few_data, val_data = setup()
    encode = lambda stories: torch.tensor(tokenizer.encode("\n".join(stories) + "\n"))
    synthetic = sample_stories(teacher, tokenizer, 1500)
    filtered = [s for s in synthetic if story_ok(s)]
    hot = sample_stories(teacher, tokenizer, 1500, temperature=1.5, seed=1)
    print(f"teacher: {teacher.n_parameters():,} parameters. student: {new_student(len(tokenizer)).n_parameters():,}")
    print(f"real data available to the student: 150 stories, {len(few_data):,} tokens")
    print(f"synthetic stories at temperature 1.0: {len(synthetic)}, of which valid {len(filtered) / len(synthetic):.1%}")
    print(f"synthetic stories at temperature 1.5: {len(hot)}, of which valid {sum(map(story_ok, hot)) / len(hot):.1%}\n")

    runs = [("150 real stories", few_data, None),
            ("150 real + teacher's soft labels", few_data, teacher),
            ("1,500 synthetic stories", encode(synthetic), None),
            ("1,500 synthetic + soft labels", encode(synthetic), teacher),
            ("synthetic at temperature 1.5", encode(hot), None),
            ("the same, invalid stories removed", encode([s for s in hot if story_ok(s)]), None)]
    print(f"{'student trained on':36} {'val loss':>9} {'valid stories':>14}")
    print(f"{'(the teacher itself)':36} {estimate_loss(teacher, val_data):>9.3f} {valid_rate(teacher, tokenizer):>14.0%}")
    for label, data, with_teacher in runs:
        student = new_student(len(tokenizer))
        train_student(student, data, steps=1500, teacher=with_teacher)
        print(f"{label:36} {estimate_loss(student, val_data):>9.3f} {valid_rate(student, tokenizer):>14.0%}")
