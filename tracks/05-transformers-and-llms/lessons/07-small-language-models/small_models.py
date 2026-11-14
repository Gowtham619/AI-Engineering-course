"""Lesson 5.7: when a small model is enough, and how to combine it with a large one.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/07-small-language-models/small_models.py

The sizing and cost functions are plain Python. The cascade experiment needs PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass


# --- Will it fit, and how fast will it run? --------------------------------------------------------------

def weights_gb(parameters: float, bits: float = 16) -> float:
    """Memory for the weights alone."""
    return parameters * bits / 8 / 1e9


def kv_cache_gb(n_layer: int, d_model: int, context: int, bits: float = 16, kv_ratio: float = 1.0) -> float:
    """Memory for the keys and values of one conversation at full context.

    Two tensors (keys and values) per layer, each context x d_model. `kv_ratio`
    is below 1 for grouped-query attention, where several query heads share a key-value head.
    """
    return 2 * n_layer * context * d_model * kv_ratio * bits / 8 / 1e9


def memory_gb(parameters: float, bits: float, n_layer: int, d_model: int, context: int,
              kv_ratio: float = 1.0, overhead: float = 1.1) -> float:
    """Weights plus one full-context KV cache (kept at 16 bits), plus 10% for the runtime."""
    return (weights_gb(parameters, bits) + kv_cache_gb(n_layer, d_model, context, 16, kv_ratio)) * overhead


def tokens_per_second(parameters: float, bits: float, memory_bandwidth_gb_s: float) -> float:
    """A ceiling on generation speed for one stream. Producing a token reads every weight once,
    so speed is limited by how fast memory can be read: bandwidth divided by model size."""
    return memory_bandwidth_gb_s / weights_gb(parameters, bits)


# --- What does it cost? ---------------------------------------------------------------------------------

def api_cost(requests: float, input_tokens: float, output_tokens: float,
             input_price_per_million: float, output_price_per_million: float) -> float:
    return requests * (input_tokens * input_price_per_million + output_tokens * output_price_per_million) / 1e6


def self_hosted_cost(hours: float, dollars_per_hour: float, replicas: int = 1) -> float:
    """A machine you run costs the same whether it serves one request or a million."""
    return hours * dollars_per_hour * replicas


def break_even_requests(input_tokens: float, output_tokens: float, input_price_per_million: float,
                        output_price_per_million: float, dollars_per_hour: float, hours: float = 730) -> float:
    """Monthly requests above which a dedicated machine is cheaper than paying per token."""
    per_request = api_cost(1, input_tokens, output_tokens, input_price_per_million, output_price_per_million)
    return self_hosted_cost(hours, dollars_per_hour) / per_request


# --- A cascade: try the small model first ------------------------------------------------------------------

@dataclass
class CascadeResult:
    threshold: float
    accuracy: float
    escalated: float          # fraction of requests sent to the large model
    cost: float               # relative to sending everything to the large model


def cascade(small_confidence: list[float], small_correct: list[bool], large_correct: list[bool],
            threshold: float, small_cost: float, large_cost: float = 1.0) -> CascadeResult:
    """Answer with the small model when its confidence reaches the threshold; otherwise ask the large one.

    Every request pays for the small model. Escalated requests pay for both.
    """
    n = len(small_confidence)
    escalate = [confidence < threshold for confidence in small_confidence]
    correct = sum(large if up else small for up, small, large in zip(escalate, small_correct, large_correct))
    escalated = sum(escalate) / n
    return CascadeResult(threshold, correct / n, escalated, (small_cost + escalated * large_cost) / large_cost)


def cheapest_threshold(small_confidence: list[float], small_correct: list[bool], large_correct: list[bool],
                       target_accuracy: float, small_cost: float) -> CascadeResult | None:
    """The lowest-cost threshold whose accuracy meets the target, or None if none does."""
    candidates = [cascade(small_confidence, small_correct, large_correct, t, small_cost)
                  for t in sorted(set(small_confidence)) + [1.01]]
    good = [c for c in candidates if c.accuracy >= target_accuracy]
    return min(good, key=lambda c: c.cost) if good else None


# --- The experiment: a real small model and a real large one -------------------------------------------------

def make_questions(stories: list[str]) -> list[tuple[str, str, str]]:
    """(kind, prompt, answer) triples. Each prompt is a story cut off just before the second
    mention of the character's name or of the object; the answer is that word."""
    from aicourse.tinytext import CHARACTERS, OBJECTS

    kinds = {"name": {name for name, _, _ in CHARACTERS}, "object": set(OBJECTS)}
    questions = []
    for story in stories:
        words = story.split(" ")
        for kind, vocabulary in kinds.items():
            positions = [i for i, word in enumerate(words) if word.strip(".") in vocabulary]
            if len(positions) >= 2 and positions[0] > 0:
                questions.append((kind, " ".join(words[:positions[1]]), words[positions[1]].strip(".")))
    return questions


def answer(model, tokenizer, prompt: str, options: list[str]) -> tuple[str, float]:
    """The model's choice among single-token options and its probability for that choice."""
    import torch

    option_ids = [tokenizer.encode(" " + option) for option in options]
    assert all(len(ids) == 1 for ids in option_ids), "each option must be one token"
    model.eval()
    with torch.no_grad():
        tokens = tokenizer.encode(prompt)[-model.config.context:]
        logits = model(torch.tensor([tokens]))[0][0, -1]
    probabilities = torch.softmax(logits[[ids[0] for ids in option_ids]], dim=-1)
    best = int(probabilities.argmax())
    return options[best], probabilities[best].item()


def run_experiment(small_steps: int = 1500, large_steps: int = 2000, n_stories: int = 2000) -> dict:
    import torch

    from aicourse.bpe import BPETokenizer
    from aicourse.tinygpt import GPT, GPTConfig, train_gpt
    from aicourse.tinytext import CHARACTERS, OBJECTS, generate_stories, train_val_split

    train_text, val_text = train_val_split(generate_stories(n_stories))
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, 512)
    data = torch.tensor(tokenizer.encode(train_text))
    models = {}
    for label, config, steps in (("small", dict(n_layer=1, n_head=2, d_model=32), small_steps),
                                 ("large", dict(n_layer=3, n_head=4, d_model=96), large_steps)):
        torch.manual_seed(0)
        models[label] = GPT(GPTConfig(vocab_size=len(tokenizer), context=64, **config))
        train_gpt(models[label], data, None, steps=steps, eval_every=steps)
    questions = make_questions(val_text.strip().split("\n"))
    options = {"name": [name for name, _, _ in CHARACTERS], "object": OBJECTS}
    small = [answer(models["small"], tokenizer, prompt, options[kind]) for kind, prompt, _ in questions]
    large = [answer(models["large"], tokenizer, prompt, options[kind]) for kind, prompt, _ in questions]
    truth = [target for _, _, target in questions]
    return {"kind": [kind for kind, _, _ in questions],
            "small_confidence": [c for _, c in small],
            "small_correct": [a == t for (a, _), t in zip(small, truth)],
            "large_correct": [a == t for (a, _), t in zip(large, truth)],
            "small_cost": models["small"].n_parameters() / models["large"].n_parameters(),
            "parameters": (models["small"].n_parameters(), models["large"].n_parameters())}


DEVICES = [("phone", 8, 50), ("laptop", 16, 100), ("workstation GPU, 24 GB", 24, 900)]   # name, GB, GB/s
MODELS = [  # name, parameters, layers, width; typical shapes for each size class
    ("1B", 1.2e9, 16, 2048), ("3B", 3.2e9, 28, 3072), ("8B", 8.0e9, 32, 4096), ("70B", 70e9, 80, 8192)]


if __name__ == "__main__":
    print(f"{'model':6} {'16-bit':>9} {'4-bit':>8} {'+ 8k context':>13}   fits (4-bit, 8k context) and tokens a second")
    for name, parameters, n_layer, d_model in MODELS:
        total = memory_gb(parameters, 4, n_layer, d_model, 8192, kv_ratio=0.25)
        fits = ", ".join(f"{device} {tokens_per_second(parameters, 4, bandwidth):.0f}/s"
                         for device, ram, bandwidth in DEVICES if total <= 0.75 * ram) or "none of these"
        print(f"{name:6} {weights_gb(parameters, 16):>7.1f}GB {weights_gb(parameters, 4):>6.1f}GB {total:>11.1f}GB   {fits}")

    monthly = break_even_requests(2000, 300, 3.0, 15.0, dollars_per_hour=1.2)
    print(f"\nbreak-even against a $1.20/hour GPU: {monthly:,.0f} requests a month ({monthly / 730 / 3600:.3f} a second)")

    r = run_experiment()
    n = len(r["small_correct"])
    small_p, large_p = r["parameters"]
    print(f"\n{n} questions. small model {small_p:,} parameters, large {large_p:,} ({1 / r['small_cost']:.0f}x)")
    print(f"small alone: {sum(r['small_correct']) / n:.1%}   large alone: {sum(r['large_correct']) / n:.1%}")
    for kind in ("object", "name"):
        rows = [i for i, k in enumerate(r["kind"]) if k == kind]
        print(f"  {kind} questions ({len(rows)}): small {sum(r['small_correct'][i] for i in rows) / len(rows):.0%} "
              f"correct, mean confidence {sum(r['small_confidence'][i] for i in rows) / len(rows):.2f}")
    print(f"  {'threshold':>9} {'accuracy':>9} {'escalated':>10} {'cost vs large only':>19}")
    for threshold in (0.0, 0.3, 0.5, 0.7, 0.9, 1.01):
        c = cascade(r["small_confidence"], r["small_correct"], r["large_correct"], threshold, r["small_cost"])
        print(f"  {threshold:>9.2f} {c.accuracy:>9.1%} {c.escalated:>10.1%} {c.cost:>19.2f}")
    best = cheapest_threshold(r["small_confidence"], r["small_correct"], r["large_correct"], 0.98, r["small_cost"])
    print(f"cheapest way to reach 98%: threshold {best.threshold:.2f}, accuracy {best.accuracy:.1%}, "
          f"cost {best.cost:.2f} of large-only")
