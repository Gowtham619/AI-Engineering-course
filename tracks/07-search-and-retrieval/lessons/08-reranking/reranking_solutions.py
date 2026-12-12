"""Solutions for lesson 7.8.

    uv run python tracks/07-search-and-retrieval/lessons/08-reranking/reranking_solutions.py
"""
from __future__ import annotations

import numpy as np

from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import load_benchmark
from reranking import FeatureReranker, FirstStage, evaluate_reranker

FEATURE_NAMES = ["bm25", "dense", "fused", "exact code match", "title overlap", "product named", "general page",
                 "comparison page"]


# 1. What the feature reranker learned ----------------------------------------------------------------------------

def feature_weights(reranker: FeatureReranker) -> list[tuple[str, float]]:
    """Coefficients on standardized features: comparable in size, sign says the direction."""
    return sorted(zip(FEATURE_NAMES, reranker.model.coef_[0]), key=lambda pair: -abs(pair[1]))


# 2. How deep to rerank -------------------------------------------------------------------------------------------

def depth_sweep(bench, stage, reranker, queries, depths=(5, 10, 20, 50, 100)) -> list[tuple[int, float, float]]:
    rows = []
    for depth in depths:
        result, seconds = evaluate_reranker(bench, stage, reranker.rerank, queries, depth)
        rows.append((depth, result["all"], seconds * 1000))
    return rows


if __name__ == "__main__":
    bench, model = load_benchmark(), CourseEmbedder.load()
    stage = FirstStage(bench, model)
    reranker = FeatureReranker(bench, stage)
    print("learned weights (standardized features):")
    for name, weight in feature_weights(reranker):
        print(f"  {name:18} {weight:+.2f}")
    print("\nrerank depth -> nDCG@10, ms per query (dev):")
    for depth, score, ms in depth_sweep(bench, stage, reranker, bench.queries["dev"]):
        print(f"  {depth:>4}  {score:.3f}  {ms:.1f}")
