"""P11 starter: hybrid retrieval with tuned fusion and a reranker, proven with numbers.

Copy this file into your own repository as p11_pipeline.py and fill in the TODOs.
The brief is in ../README.md.

    python p11_pipeline.py
"""
from __future__ import annotations

from aicourse.bm25 import BM25  # noqa: F401
from aicourse.embedder import CourseEmbedder
from aicourse.ireval import evaluate, per_query  # noqa: F401
from aicourse.searchdata import Benchmark, load_benchmark  # noqa: F401


class Pipeline:
    def __init__(self, bench: Benchmark, model: CourseEmbedder, depth: int = 100) -> None:
        raise NotImplementedError     # TODO: BM25 with a code-aware analyzer, document vectors, settings

    def retrieve(self, query: str):
        raise NotImplementedError     # TODO: top `depth` from each retriever, plus every document's cosine score

    def fuse(self, retrieved, method: str):
        # TODO: "keyword", "dense", "rrf" (with a BM25 weight) and "weighted" (z-score normalization, alpha).
        # Return candidates in order, each with the signals your reranker will use.
        raise NotImplementedError

    def tune(self, dev) -> None:
        raise NotImplementedError     # TODO: choose alpha and the RRF weight on development queries only

    def train_reranker(self) -> None:
        raise NotImplementedError     # TODO: features per candidate, trained on the training products

    def search(self, query: str, method: str = "weighted", rerank_depth: int | None = 20, k: int = 10) -> list[str]:
        raise NotImplementedError     # TODO: retrieve, fuse, rerank the head, return k ids


def randomization_test(a: list[float], b: list[float], trials: int = 5000) -> float:
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: tune on dev, train the reranker, then report every configuration on test: nDCG@10 overall and by
    # query type, milliseconds per query, and the final pipeline against each single retriever with a p-value.
    raise NotImplementedError
