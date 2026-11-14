"""Lesson 5.5: what it takes to pretrain a model: compute, data and scale.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/05-pretraining-and-foundation-models/pretraining.py

The calculators and the data pipeline are plain Python. The data-scaling
experiment at the end needs PyTorch.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


# --- Compute -------------------------------------------------------------------------------------

def training_flops(parameters: float, tokens: float) -> float:
    """Floating-point operations to train a transformer: about 6 per parameter per token.

    A forward pass costs about 2 operations per parameter per token (one
    multiply and one add for each weight). The backward pass costs about twice
    the forward pass. 2 + 4 = 6.
    """
    return 6 * parameters * tokens


def inference_flops(parameters: float, tokens: float) -> float:
    """Forward pass only: about 2 operations per parameter per token."""
    return 2 * parameters * tokens


def gpu_hours(flops: float, gpu_flops_per_second: float = 1e15, utilization: float = 0.4) -> float:
    """Hours on one accelerator. The defaults are rough: a current data-centre GPU
    peaks near 1e15 operations a second in mixed precision, and real training
    jobs achieve well under half of the peak."""
    return flops / (gpu_flops_per_second * utilization) / 3600


def training_cost(parameters: float, tokens: float, dollars_per_gpu_hour: float = 2.5, **gpu) -> float:
    return gpu_hours(training_flops(parameters, tokens), **gpu) * dollars_per_gpu_hour


def compute_optimal_tokens(parameters: float, tokens_per_parameter: float = 20.0) -> float:
    """The Chinchilla rule of thumb: for a fixed compute budget, train on about 20 tokens per parameter."""
    return parameters * tokens_per_parameter


def weights_gigabytes(parameters: float, bits: int = 16) -> float:
    return parameters * bits / 8 / 1e9


# --- Data ----------------------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Lower-case and collapse whitespace, so that trivial differences do not hide duplicates."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def fingerprint(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    """Every run of k consecutive words. Two texts that share most shingles are near-duplicates."""
    words = normalize(text).split()
    return {tuple(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def quality_problem(text: str, min_words: int = 20) -> str | None:
    """Why a document should be dropped, or None if it passes. Deliberately simple rules."""
    words = text.split()
    if len(words) < min_words:
        return "too short"
    letters = sum(c.isalpha() or c.isspace() for c in text)
    if letters / len(text) < 0.8:
        return "mostly symbols"
    if len(set(words)) / len(words) < 0.3:
        return "repetitive"
    return None


@dataclass
class PipelineReport:
    kept: list[str]
    dropped: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.kept) + sum(self.dropped.values())


def clean_corpus(documents: list[str], near_duplicate_threshold: float = 0.8) -> PipelineReport:
    """Quality filter, then exact deduplication, then near-duplicate removal. Order matters:
    the cheap steps run first so that the expensive one sees fewer documents."""
    dropped = {"too short": 0, "mostly symbols": 0, "repetitive": 0, "exact duplicate": 0, "near duplicate": 0}
    seen: set[str] = set()
    kept: list[str] = []
    kept_shingles: list[set] = []
    for document in documents:
        problem = quality_problem(document)
        if problem:
            dropped[problem] += 1
            continue
        digest = fingerprint(document)
        if digest in seen:
            dropped["exact duplicate"] += 1
            continue
        seen.add(digest)
        mine = shingles(document)
        # Quadratic, which is fine for a lesson. At web scale this comparison is done with MinHash and LSH.
        if any(jaccard(mine, other) >= near_duplicate_threshold for other in kept_shingles):
            dropped["near duplicate"] += 1
            continue
        kept.append(document)
        kept_shingles.append(mine)
    return PipelineReport(kept, dropped)


# --- Scale -----------------------------------------------------------------------------------------

def data_scaling(sizes: tuple[int, ...] = (50, 150, 500, 1800), steps: int = 1200) -> list[tuple[int, int, float, float]]:
    """Train the same model on growing amounts of data. Returns (stories, tokens, train loss, val loss)."""
    import torch

    from aicourse.bpe import BPETokenizer
    from aicourse.tinygpt import GPT, GPTConfig, estimate_loss, train_gpt
    from aicourse.tinytext import generate_stories, train_val_split

    train_text, val_text = train_val_split(generate_stories(2000))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, 512)
    val_data = torch.tensor(tokenizer.encode(val_text))
    stories = train_text.strip().split("\n")
    rows = []
    for size in sizes:
        train_data = torch.tensor(tokenizer.encode("\n".join(stories[:size]) + "\n"))
        torch.manual_seed(0)
        model = GPT(GPTConfig(vocab_size=len(tokenizer), context=64, n_layer=3, n_head=4, d_model=96))
        train_gpt(model, train_data, None, steps=steps, eval_every=steps)
        rows.append((size, len(train_data), estimate_loss(model, train_data), estimate_loss(model, val_data)))
    return rows


MODELS = [  # (name, parameters, training tokens): published or widely reported figures
    ("this course's GPT", 391_008, 2_000 * 32 * 64),
    ("GPT-2 small", 124e6, 9e9),
    ("GPT-3", 175e9, 300e9),
    ("a 70B open model", 70e9, 15e12),
]

SAMPLE_DOCUMENTS = [
    "The transformer architecture replaced recurrence with attention, which lets every token read every "
    "other token in one step and made training on very large corpora practical for the first time.",
    "The transformer architecture replaced recurrence with attention, which lets every token read every "
    "other token in one step and made training on very large corpora practical for the first time.",
    "the  transformer architecture replaced recurrence with attention, which lets every token read every "
    "other token in one step and made training on very large corpora practical for the first time. Share this!",
    "Click here. Subscribe now.",
    "$$$ >>> ||| ### 404 ### ||| <<< $$$ {{{ }}} [[[ ]]] === +++ --- *** %%% ^^^ &&& ((( ))) ~~~ ``` ;;; ::: ??? !!! 000",
    "buy now buy now buy now buy now buy now buy now buy now buy now buy now buy now buy now buy now",
    "Byte-pair encoding builds a vocabulary by merging the most frequent adjacent pair of symbols again "
    "and again, so that common words become single tokens while rare words are spelled out in pieces.",
]


if __name__ == "__main__":
    print(f"{'model':22} {'parameters':>11} {'tokens':>9} {'FLOPs':>9} {'GPU-hours':>12} {'cost at $2.50':>14}")
    for name, parameters, tokens in MODELS:
        flops = training_flops(parameters, tokens)
        print(f"{name:22} {parameters:>11.3g} {tokens:>9.3g} {flops:>9.2g} {gpu_hours(flops):>12,.3g} "
              f"{'$' + format(training_cost(parameters, tokens), ',.2f'):>14}")

    report = clean_corpus(SAMPLE_DOCUMENTS)
    print(f"\ndata pipeline: {report.total} documents in, {len(report.kept)} kept")
    for reason, count in report.dropped.items():
        print(f"  dropped, {reason}: {count}")

    print("\nthe same model and steps, more data:")
    print(f"  {'stories':>8} {'tokens':>8} {'train loss':>11} {'val loss':>9}")
    for size, tokens, train_loss, val_loss in data_scaling():
        print(f"  {size:>8,} {tokens:>8,} {train_loss:>11.3f} {val_loss:>9.3f}")
