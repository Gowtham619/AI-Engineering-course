"""Solutions for lesson 5.4.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/04-encoders-decoders-and-model-families/model_families_solutions.py
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from aicourse.bpe import BPETokenizer
from aicourse.tinygpt import GPTConfig
from model_families import Encoder, prepare, train_encoder


# 1. The three attention patterns -------------------------------------------------------------------

def attention_pattern(family: str, source: int, target: int = 0) -> torch.Tensor:
    """Who may attend to whom, as a boolean matrix (row attends to column).

    encoder: (source, source), all True. decoder: (target, target), lower
    triangular. encoder-decoder: (target, source + target); each target
    position sees every source token and the target tokens up to itself.
    """
    if family == "encoder":
        return torch.ones(source, source, dtype=torch.bool)
    causal = torch.tril(torch.ones(target, target, dtype=torch.bool))
    if family == "decoder":
        return causal
    if family == "encoder-decoder":
        return torch.cat([torch.ones(target, source, dtype=torch.bool), causal], dim=1)
    raise ValueError(family)


# 2. Sentence embeddings from an encoder --------------------------------------------------------------

@torch.no_grad()
def embed(encoder: Encoder, tokenizer: BPETokenizer, texts: list[str]) -> torch.Tensor:
    """Mean-pool the encoder's token vectors into one vector per text: (n, d_model)."""
    encoder.eval()
    vectors = []
    for text in texts:
        tokens = torch.tensor([tokenizer.encode(text)[:encoder.config.context]])
        vectors.append(encoder.hidden(tokens)[0].mean(dim=0))
    return torch.stack(vectors)


# 3. Search with the embeddings ------------------------------------------------------------------------

def nearest(encoder: Encoder, tokenizer: BPETokenizer, query: str, texts: list[str], k: int = 3) -> list[int]:
    """Indices of the k texts whose embeddings have the highest cosine similarity to the query's."""
    vectors = F.normalize(embed(encoder, tokenizer, texts), dim=1)
    q = F.normalize(embed(encoder, tokenizer, [query]), dim=1)[0]
    return (vectors @ q).topk(min(k, len(texts))).indices.tolist()


# 4. How much of each sequence trains the model? -----------------------------------------------------

def training_signal(objective: str, sequence_length: int, mask_rate: float = 0.15) -> float:
    """The expected number of positions per sequence that contribute to the loss."""
    if objective == "causal":
        return float(sequence_length)                 # every position predicts its successor
    if objective == "masked":
        return sequence_length * mask_rate            # only the chosen positions are scored
    raise ValueError(objective)


if __name__ == "__main__":
    print(attention_pattern("encoder-decoder", source=3, target=3).int())
    print(f"\npositions trained per 64-token sequence: causal {training_signal('causal', 64):.0f}, "
          f"masked at 15% {training_signal('masked', 64):.1f}, masked at 30% {training_signal('masked', 64, 0.3):.1f}")

    tokenizer, mask_id, train_data, val_stories = prepare()
    config = GPTConfig(vocab_size=len(tokenizer), context=64, n_layer=3, n_head=4, d_model=96)
    torch.manual_seed(0)
    encoder = Encoder(config)
    train_encoder(encoder, train_data, mask_id, steps=3000)
    query = val_stories[0]
    print(f"\nquery:   {query}")
    for i in nearest(encoder, tokenizer, query, val_stories[1:], k=2):
        print(f"nearest: {val_stories[1 + i]}")
