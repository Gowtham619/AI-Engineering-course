"""Solutions for lesson 7.7.

    uv run python tracks/07-search-and-retrieval/lessons/07-hybrid-search/hybrid_solutions.py
"""
from __future__ import annotations

import re

import numpy as np

from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import Benchmark, load_benchmark
from hybrid import Scored, by_type, dense_results, keyword_results, rrf, tune_alpha, weighted

CODE = re.compile(r"\b[A-Z]{2}-\d{4}\b")


# 1. Fusion with a weaker embedding model ------------------------------------------------------------------------------

class Truncated:
    """The course model cut to its first d dimensions: a deliberately weaker embedding model."""

    def __init__(self, model: CourseEmbedder, d: int) -> None:
        self.model, self.d = model, d

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts)[:, :self.d]
        return v / np.linalg.norm(v, axis=1, keepdims=True)


# 2. Query-dependent weights -------------------------------------------------------------------------------------------

def routed(keyword: Scored, dense: Scored, queries: list[tuple[str, str]], alpha_code: float, alpha_other: float) -> Scored:
    """A different blend per query: lean on BM25 when the query contains an identifier, on embeddings otherwise."""
    text = dict(queries)
    out = {}
    for qid in keyword:
        alpha = alpha_code if CODE.search(text[qid]) else alpha_other
        out.update(weighted({qid: keyword[qid]}, {qid: dense[qid]}, alpha, "z-score"))
    return out


def tune_routing(bench: Benchmark, keyword: Scored, dense: Scored, queries: list[tuple[str, str]]) -> tuple[float, float]:
    grid = np.round(np.arange(0, 1.01, 0.1), 2)
    best = max(((by_type(bench, routed(keyword, dense, queries, a, b), queries)["all"], a, b) for a in grid for b in grid))
    return float(best[1]), float(best[2])


if __name__ == "__main__":
    bench, model = load_benchmark(), CourseEmbedder.load()
    dev, test = bench.queries["dev"], bench.queries["test"]
    kw_dev, kw = keyword_results(bench, dev), keyword_results(bench, test)

    weak = Truncated(model, 16)
    dn_dev, dn = dense_results(bench, dev, weak), dense_results(bench, test, weak)
    alpha, _ = tune_alpha(bench, kw_dev, dn_dev, dev, "z-score")
    print("with a weaker embedding model (16 dimensions):")
    for label, results in (("BM25", kw), ("embeddings", dn), ("RRF (k = 60)", rrf(kw, dn)),
                           (f"weighted, z-score, alpha {alpha:.1f}", weighted(kw, dn, alpha, "z-score"))):
        r = by_type(bench, results, test)
        print(f"  {label:30} all {r['all']:.3f}  paraphrase {r['paraphrase']:.3f}  code {r['code']:.3f}")

    dn_dev, dn = dense_results(bench, dev, model), dense_results(bench, test, model)
    a_code, a_other = tune_routing(bench, kw_dev, dn_dev, dev)
    r = by_type(bench, routed(kw, dn, test, a_code, a_other), test)
    print(f"\nrouting by query (alpha {a_code:.1f} with a code, {a_other:.1f} without), full model: "
          f"all {r['all']:.3f}  keyword {r['keyword']:.3f}  paraphrase {r['paraphrase']:.3f}  code {r['code']:.3f}")
