"""Solutions for lesson 7.4.

    uv run --group dl python tracks/07-search-and-retrieval/lessons/04-embedding-models/embeddings_solutions.py
"""
from __future__ import annotations

import numpy as np

import embeddings
from aicourse.searchdata import load_benchmark
from embeddings import by_type, dense_run, train_biencoder


def evaluate_model(bench, encode) -> dict[str, float]:
    doc_ids, texts = list(bench.docs), list(bench.docs.values())
    return by_type(bench, dense_run(doc_ids, encode(texts), bench.queries["dev"], encode), bench.queries["dev"])


# 1. How many dimensions? ------------------------------------------------------------------------------------------------

def dimension_sweep(bench, dims=(8, 16, 32, 64, 128), steps: int = 400):
    return [(d, evaluate_model(bench, train_biencoder(bench, steps=steps, dim=d)[0])["all"]) for d in dims]


# 2. How much training data? -------------------------------------------------------------------------------------------------

def data_sweep(bench, fractions=(0.1, 0.25, 0.5, 1.0), steps: int = 400):
    rows = []
    original = embeddings.training_pairs
    try:
        for fraction in fractions:
            all_pairs = original(bench)
            keep = all_pairs[:max(64, int(len(all_pairs) * fraction))]
            embeddings.training_pairs = lambda bench, split="train", keep=keep: keep
            rows.append((len(keep), evaluate_model(bench, train_biencoder(bench, steps=steps)[0])["paraphrase"]))
    finally:
        embeddings.training_pairs = original
    return rows


# 3. The temperature of the contrastive loss -----------------------------------------------------------------------------------

def temperature_sweep(bench, temperatures=(0.01, 0.05, 0.2, 1.0), steps: int = 400):
    return [(t, evaluate_model(bench, train_biencoder(bench, steps=steps, temperature=t)[0])["all"]) for t in temperatures]


# 4. What an unseen word does ---------------------------------------------------------------------------------------------------

def nearest_titles(bench, encode, query: str, k: int = 5) -> list[str]:
    doc_ids, texts = list(bench.docs), list(bench.docs.values())
    scores = encode(texts) @ encode([query])[0]
    return [bench.docs[doc_ids[i]].split("\n")[0] for i in np.argsort(-scores)[:k]]


if __name__ == "__main__":
    bench = load_benchmark()
    print("dimensions -> dev nDCG@10:", [(d, round(s, 3)) for d, s in dimension_sweep(bench)])
    print("training pairs -> dev paraphrase nDCG@10:", [(n, round(s, 3)) for n, s in data_sweep(bench)])
    print("temperature -> dev nDCG@10:", [(t, round(s, 3)) for t, s in temperature_sweep(bench)])
    encode = train_biencoder(bench)[0]
    product = next(p for p in bench.products if p.split == "test")
    print(f"\nnearest articles to '{product.code} firmware update' (the code was never seen in training):")
    for title in nearest_titles(bench, encode, f"{product.code} firmware update"):
        print(f"  {title}")
    print(f"the product is {product.name}")
