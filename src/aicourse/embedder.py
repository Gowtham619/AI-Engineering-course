"""The course embedding model: a small bi-encoder for the search benchmark, with numpy inference.

Lesson 7.4 builds and trains a bi-encoder from scratch. This module holds one
trained copy, with the settings lesson 7.4 chose on the development products,
saved as a small file (data/course_embedder.npz), so later lessons can load it
the way you would load a downloaded pretrained model. Inference needs only numpy.

    from aicourse.embedder import CourseEmbedder
    model = CourseEmbedder.load()
    vectors = model.encode(["battery life of the Nova phone"])     # (1, 128), unit length

To retrain it (needs PyTorch): uv run --group dl python -m aicourse.embedder
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

WORD = re.compile(r"[a-z0-9]+")
DEFAULT_PATH = Path(__file__).parent / "data" / "course_embedder.npz"


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def _gelu(x: np.ndarray) -> np.ndarray:
    """The tanh form of GELU, the same function the model was trained with."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


class CourseEmbedder:
    def __init__(self, vocab: list[str], buckets: int, embedding: np.ndarray, w1: np.ndarray, b1: np.ndarray,
                 w2: np.ndarray, b2: np.ndarray, max_len: int = 48) -> None:
        self.ids = {w: i + 1 for i, w in enumerate(vocab)}
        self.vocab, self.buckets, self.max_len = vocab, buckets, max_len
        self.embedding, self.w1, self.b1, self.w2, self.b2 = embedding, w1, b1, w2, b2

    @property
    def dim(self) -> int:
        return self.embedding.shape[1]

    def token_ids(self, text: str) -> list[int]:
        """Known words have their own row; unseen words are hashed into shared rows, as in lesson 7.4."""
        out = [self.ids.get(w) or len(self.ids) + 1 + (sum(map(ord, w)) * 2654435761) % self.buckets
               for w in words(text)[:self.max_len]]
        return out or [0]

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            x = self.embedding[[i for i in self.token_ids(text) if i]] if self.token_ids(text) != [0] else \
                np.zeros((1, self.dim), dtype=np.float32)
            x = x + _gelu(x @ self.w1.T + self.b1) @ self.w2.T + self.b2
            pooled = x.mean(axis=0)
            vectors[row] = pooled / max(np.linalg.norm(pooled), 1e-9)
        return vectors

    def token_vectors(self, text: str) -> np.ndarray:
        """One unit vector per token, before pooling: what late-interaction (ColBERT-style) scoring compares."""
        ids = [i for i in self.token_ids(text) if i]
        if not ids:
            return np.zeros((1, self.dim), dtype=np.float32)
        x = self.embedding[ids]
        x = x + _gelu(x @ self.w1.T + self.b1) @ self.w2.T + self.b2
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    def save(self, path: Path = DEFAULT_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, vocab=np.array(self.vocab), buckets=self.buckets, embedding=self.embedding,
                            w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> CourseEmbedder:
        data = np.load(path)
        return cls([str(w) for w in data["vocab"]], int(data["buckets"]), data["embedding"], data["w1"], data["b1"],
                   data["w2"], data["b2"])


def train(steps: int = 600, batch_size: int = 64, dim: int = 128, temperature: float = 0.2, buckets: int = 256,
          seed: int = 0) -> CourseEmbedder:
    """Lesson 7.4's recipe with its tuned settings: InfoNCE, in-batch and hard negatives, train products only."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    from aicourse.searchdata import load_benchmark

    bench = load_benchmark()
    pairs = [(t, next(d for d, g in bench.qrels[q].items() if g == 2)) for q, t in bench.queries["train"]]
    counts = Counter(w for t in list(bench.docs.values()) + [q for q, _ in pairs] for w in words(t))
    vocab = sorted(w for w, c in counts.items() if c >= 2)
    model = CourseEmbedder(vocab, buckets, *(np.zeros(1),) * 5)          # used only for tokenization here

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    embedding = nn.Embedding(len(vocab) + buckets + 1, dim, padding_idx=0)
    mix = nn.Sequential(nn.Linear(dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
    params = list(embedding.parameters()) + list(mix.parameters())
    optimizer = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.01)

    def encode(texts: list[str]) -> torch.Tensor:
        rows = [model.token_ids(t) for t in texts]
        width = max(map(len, rows))
        ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
        mask = (ids > 0).float().unsqueeze(-1)
        x = embedding(ids)
        x = x + mix(x)
        return F.normalize((x * mask).sum(1) / mask.sum(1).clamp(min=1), dim=-1)

    def hard_negative(doc_id: str) -> str:
        title = bench.docs[doc_id].split(":")[0]
        same = [d for d, t in bench.docs.items() if t.startswith(title + ":") and d != doc_id]
        return same[(int(doc_id[1:]) * 7) % len(same)]

    for _ in range(steps):
        batch = [pairs[i] for i in rng.choice(len(pairs), batch_size, replace=False)]
        doc_ids = list(dict.fromkeys(d for _, d in batch))
        doc_ids += [n for n in (hard_negative(d) for _, d in batch) if n not in doc_ids]
        logits = encode([t for t, _ in batch]) @ encode([bench.docs[d] for d in doc_ids]).T / temperature
        loss = F.cross_entropy(logits, torch.tensor([doc_ids.index(d) for _, d in batch]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    weights = [p.detach().numpy().astype(np.float32) for p in
               (embedding.weight, mix[0].weight, mix[0].bias, mix[2].weight, mix[2].bias)]
    return CourseEmbedder(vocab, buckets, *weights)


if __name__ == "__main__":
    trained = train()
    trained.save()
    print(f"saved {DEFAULT_PATH} ({DEFAULT_PATH.stat().st_size / 1024:.0f} KB), vocabulary {len(trained.vocab)}")
