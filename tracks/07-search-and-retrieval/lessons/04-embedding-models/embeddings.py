"""Lesson 7.4: embedding models. Turn text into vectors so that similar meanings are close together.

    uv run --group dl python tracks/07-search-and-retrieval/lessons/04-embedding-models/embeddings.py

Two models built from scratch and compared with BM25 on the benchmark:
  LSA          TF-IDF and a truncated SVD (lesson 3.2): classical, unsupervised, numpy only
  bi-encoder   a small network trained with a contrastive loss on query-document pairs (needs PyTorch)
Training uses only the train products; every number is measured on products the models never saw.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter

import numpy as np

from aicourse.bm25 import BM25
from aicourse.ireval import evaluate
from aicourse.searchdata import Benchmark, load_benchmark

WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def dense_run(doc_ids: list[str], doc_vectors: np.ndarray, queries: list[tuple[str, str]], encode_queries,
              k: int = 100) -> dict[str, list[str]]:
    """Exact nearest-neighbour search by cosine similarity: vectors are unit length, so one matrix product."""
    q = encode_queries([text for _, text in queries])
    scores = q @ doc_vectors.T
    top = np.argsort(-scores, axis=1)[:, :k]
    return {qid: [doc_ids[j] for j in row] for (qid, _), row in zip(queries, top)}


def by_type(bench: Benchmark, run: dict[str, list[str]], queries: list[tuple[str, str]]) -> dict[str, float]:
    out = {"all": evaluate(run, bench.qrels, 10, [q for q, _ in queries])["ndcg@10"]}
    for kind in ("keyword", "paraphrase", "code"):
        out[kind] = evaluate(run, bench.qrels, 10, [q for q, _ in queries if bench.query_types[q] == kind])["ndcg@10"]
    return out


# --- LSA: dense vectors from co-occurrence --------------------------------------------------------------------------

class LSA:
    """Words that occur in similar documents get similar vectors, because the SVD keeps the directions
    that explain most of the term-document matrix. No labels needed."""

    def __init__(self, texts: list[str], dim: int = 64, min_count: int = 2) -> None:
        counts = Counter(w for t in texts for w in set(words(t)))
        self.vocab = {w: i for i, w in enumerate(sorted(w for w, c in counts.items() if c >= min_count))}
        self.idf = np.zeros(len(self.vocab))
        for w, i in self.vocab.items():
            self.idf[i] = math.log(len(texts) / counts[w])
        matrix = self._tfidf(texts)
        _, _, vt = np.linalg.svd(matrix, full_matrices=False)
        self.components = vt[:dim].T                      # vocabulary x dim

    def _tfidf(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), len(self.vocab)))
        for row, t in enumerate(texts):
            for w, c in Counter(words(t)).items():
                if w in self.vocab:
                    m[row, self.vocab[w]] = (1 + math.log(c)) * self.idf[self.vocab[w]]
        return m

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self._tfidf(texts) @ self.components
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


# --- A bi-encoder trained with a contrastive loss -------------------------------------------------------------------------

class Vocabulary:
    """Words seen in training get their own ID; anything else is hashed into one of `buckets` shared IDs,
    so an unseen word (a new model code, a typo) still gets some vector, just not a learned one."""

    def __init__(self, texts: list[str], min_count: int = 2, buckets: int = 256) -> None:
        counts = Counter(w for t in texts for w in words(t))
        self.ids = {w: i + 1 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= min_count))}
        self.buckets = buckets

    def __len__(self) -> int:
        return len(self.ids) + self.buckets + 1

    def encode(self, text: str, max_len: int = 48) -> list[int]:
        out = []
        for w in words(text)[:max_len]:
            out.append(self.ids.get(w) or len(self.ids) + 1 + (sum(map(ord, w)) * 2654435761) % self.buckets)
        return out or [0]


def build_biencoder(vocab_size: int, dim: int = 64):
    import torch
    from torch import nn

    class BiEncoder(nn.Module):
        """Token embeddings, a small feed-forward layer, mean pooling, unit length. The same network encodes
        queries and documents (a shared, or 'siamese', encoder)."""

        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, dim, padding_idx=0)
            self.mix = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            mask = (ids > 0).float().unsqueeze(-1)
            x = self.embed(ids)
            x = x + self.mix(x)
            pooled = (x * mask).sum(1) / mask.sum(1).clamp(min=1)
            return nn.functional.normalize(pooled, dim=-1)

    return BiEncoder()


def pad(batch: list[list[int]]):
    import torch
    width = max(map(len, batch))
    return torch.tensor([row + [0] * (width - len(row)) for row in batch])


def training_pairs(bench: Benchmark, split: str = "train") -> list[tuple[str, str]]:
    """(query, answering document) for every query about the given products."""
    return [(text, next(d for d, g in bench.qrels[qid].items() if g == 2)) for qid, text in bench.queries[split]]


def hard_negative_for(bench: Benchmark, doc_id: str) -> str:
    """Another article about the same product: close in wording, wrong in meaning."""
    title = bench.docs[doc_id].split(":")[0]
    same = [d for d, t in bench.docs.items() if t.startswith(title + ":") and d != doc_id]
    return same[(int(doc_id[1:]) * 7) % len(same)]


def train_biencoder(bench: Benchmark, steps: int = 600, batch_size: int = 64, temperature: float = 0.05,
                    hard_negatives: bool = False, dim: int = 64, seed: int = 0):
    """InfoNCE with in-batch negatives: each query must pick out its own document from every document in the
    batch. With `hard_negatives`, each batch also contains a same-product article for every query."""
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pairs = training_pairs(bench)
    vocab = Vocabulary([t for t in bench.docs.values()] + [q for q, _ in pairs])
    model = build_biencoder(len(vocab), dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    losses = []
    for _ in range(steps):
        batch = [pairs[i] for i in rng.choice(len(pairs), batch_size, replace=False)]
        doc_ids = list(dict.fromkeys(d for _, d in batch))           # duplicates would be false negatives
        if hard_negatives:
            doc_ids += [n for n in (hard_negative_for(bench, d) for _, d in batch) if n not in doc_ids]
        q = model(pad([vocab.encode(t) for t, _ in batch]))
        d = model(pad([vocab.encode(bench.docs[i]) for i in doc_ids]))
        targets = torch.tensor([doc_ids.index(doc) for _, doc in batch])
        loss = F.cross_entropy(q @ d.T / temperature, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    model.eval()

    def encode(texts: list[str]) -> np.ndarray:
        with torch.no_grad():
            return np.concatenate([model(pad([vocab.encode(t) for t in texts[i:i + 256]])).numpy()
                                   for i in range(0, len(texts), 256)])
    return encode, losses, vocab, model


if __name__ == "__main__":
    bench = load_benchmark()
    test = bench.queries["test"]
    doc_ids, doc_texts = list(bench.docs), list(bench.docs.values())
    rows = {"BM25": by_type(bench, BM25().add_all(bench.docs).run(test), test)}

    start = time.perf_counter()
    lsa = LSA(doc_texts)
    rows["LSA, 64 dimensions"] = by_type(bench, dense_run(doc_ids, lsa.encode(doc_texts), test, lsa.encode), test)
    print(f"LSA fitted in {time.perf_counter() - start:.2f} s, vocabulary {len(lsa.vocab)}")

    try:
        import torch  # noqa: F401
    except ImportError:
        torch = None
    if torch is not None:
        for label, options in (("bi-encoder, in-batch negatives", {}),
                               ("bi-encoder, + hard negatives", {"hard_negatives": True}),
                               ("tuned on dev: 128 dims, T = 0.2", {"hard_negatives": True, "dim": 128, "temperature": 0.2})):
            start = time.perf_counter()
            encode, losses, vocab, model = train_biencoder(bench, **options)
            rows[label] = by_type(bench, dense_run(doc_ids, encode(doc_texts), test, encode), test)
            print(f"{label}: trained in {time.perf_counter() - start:.1f} s, loss {losses[0]:.2f} -> "
                  f"{np.mean(losses[-50:]):.2f}, {sum(p.numel() for p in model.parameters()):,} parameters")

    print(f"\nnDCG@10 on {len(test)} test queries about products never seen in training:")
    print(f"{'model':32} {'all':>6} {'keyword':>8} {'paraphrase':>11} {'code':>6}")
    for label, r in rows.items():
        print(f"{label:32} {r['all']:>6.3f} {r['keyword']:>8.3f} {r['paraphrase']:>11.3f} {r['code']:>6.3f}")
