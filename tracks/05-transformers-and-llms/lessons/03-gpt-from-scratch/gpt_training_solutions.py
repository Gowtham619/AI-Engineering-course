"""Solutions for lesson 5.3.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/03-gpt-from-scratch/gpt_training_solutions.py
"""
from __future__ import annotations

import math

import torch

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPT, GPTConfig, get_batch
from gpt_training import prepare_data, train_model


# 1. Loss in other units -------------------------------------------------------------------------

def perplexity(loss: float) -> float:
    """The number of equally likely tokens the model is, in effect, choosing between."""
    return math.exp(loss)


def bits_per_character(loss: float, tokens: int, characters: int) -> float:
    """Loss per token in nats -> bits per character, which is comparable across tokenizers."""
    return loss / math.log(2) * tokens / characters


# 2. Look at the distribution, not only the sample ---------------------------------------------------

@torch.no_grad()
def next_token_distribution(model: GPT, tokenizer: BPETokenizer, prompt: str, k: int = 5) -> list[tuple[str, float]]:
    """The k most likely next tokens after `prompt`, with their probabilities."""
    model.eval()
    tokens = torch.tensor([tokenizer.encode(prompt)])
    probabilities = torch.softmax(model(tokens)[0][0, -1], dim=-1)
    top = probabilities.topk(k)
    return [(tokenizer.decode([i]), p) for i, p in zip(top.indices.tolist(), top.values.tolist())]


# 3. The first check on any training loop -----------------------------------------------------------

def overfit_one_batch(config: GPTConfig, data: torch.Tensor, steps: int = 150, seed: int = 0) -> float:
    """Train on a single fixed batch. A correct model and loop drive the loss towards zero."""
    torch.manual_seed(seed)
    model = GPT(config)
    x, y = get_batch(data, config.context, 4, torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model(x, y)[1].item()


# 4. The logit lens (the stretch exercise of lesson 5.2) -----------------------------------------------

@torch.no_grad()
def logit_lens(model: GPT, tokens: torch.Tensor) -> list[int]:
    """The top next-token prediction read from the residual stream after the
    embeddings and after each block: n_layer + 1 token IDs."""
    model.eval()
    positions = torch.arange(tokens.shape[1])
    x = model.token_embedding(tokens) + model.position_embedding(positions)
    read = lambda stream: model.head(model.norm(stream))[0, -1].argmax().item()
    predictions = [read(x)]
    for block in model.blocks:
        x = block(x)
        predictions.append(read(x))
    return predictions


# 5. How the loss depends on model size ------------------------------------------------------------

def size_sweep(train_data: torch.Tensor, val_data: torch.Tensor, vocab_size: int, steps: int = 600):
    """Validation loss for a few model sizes at a fixed number of steps."""
    rows = []
    for n_layer, d_model in ((1, 32), (2, 64), (3, 96)):
        model, history = train_model(GPTConfig(vocab_size, 64, n_layer, 4, d_model), train_data, val_data, steps)
        rows.append((n_layer, d_model, model.n_parameters(), history["val_loss"][-1]))
    return rows


if __name__ == "__main__":
    tokenizer, train_data, val_data = prepare_data()
    config = GPTConfig(vocab_size=len(tokenizer), context=64, n_layer=3, n_head=4, d_model=96)
    model, history = train_model(config, train_data, val_data, steps=1500)
    loss = history["val_loss"][-1]
    characters = len(tokenizer.decode(val_data.tolist()))
    print(f"validation loss {loss:.3f} = perplexity {perplexity(loss):.2f} = "
          f"{bits_per_character(loss, len(val_data), characters):.3f} bits per character")

    for prompt in ("once there was a", "once there was a fox named", "mia the cat lived in a town. one day"):
        shown = ", ".join(f"{piece!r} {p:.2f}" for piece, p in next_token_distribution(model, tokenizer, prompt))
        print(f"after {prompt!r}: {shown}")

    print(f"\nloss after overfitting one batch: {overfit_one_batch(config, train_data):.4f}")

    prompt = "tom the dog lived in a farm. one day"
    lens = logit_lens(model, torch.tensor([tokenizer.encode(prompt)]))
    print(f"logit lens after {prompt!r}: {[tokenizer.decode([i]) for i in lens]}")

    print("\nsize sweep at 600 steps:")
    for n_layer, d_model, parameters, val_loss in size_sweep(train_data, val_data, len(tokenizer)):
        print(f"  {n_layer} layers, width {d_model:>2}: {parameters:>8,} parameters, val loss {val_loss:.3f}")
