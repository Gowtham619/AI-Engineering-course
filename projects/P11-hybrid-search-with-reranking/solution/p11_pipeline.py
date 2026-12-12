"""P11 reference solution: hybrid retrieval with tuned fusion and a learned reranker, proven with numbers.

    python p11_pipeline.py                 # tune on dev, report every stage on test with significance and latency

Retrievers: BM25 (aicourse.bm25 with a code-aware analyzer) and the course embedding model.
Fusion: RRF and weighted z-score fusion, both tuned on the development products.
Reranker: logistic regression over query-document features, trained on the training products.
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass

import numpy as np

from aicourse.bm25 import BM25
from aicourse.embedder import CourseEmbedder
from aicourse.ireval import evaluate, per_query
from aicourse.searchdata import Benchmark, load_benchmark

WORD = re.compile(r"[a-z0-9]+")
CODE = re.compile(r"\b[a-z]{2}-\d{4}\b")


def code_aware(text: str) -> list[str]:
    """Lowercased words plus whole model codes as single terms (lesson 7.3)."""
    lowered = text.lower()
    return WORD.findall(lowered) + CODE.findall(lowered)


Candidates = list[tuple[str, dict]]


@dataclass
class Retrieved:
    keyword: list[tuple[str, float]]
    dense: list[tuple[str, float]]
    dense_all: np.ndarray                     # cosine similarity to every document, for exact features


class Pipeline:
    def __init__(self, bench: Benchmark, model: CourseEmbedder, depth: int = 100) -> None:
        self.bench, self.model, self.depth = bench, model, depth
        self.ids = list(bench.docs)
        self.position = {d: i for i, d in enumerate(self.ids)}
        self.bm25 = BM25(analyzer=code_aware).add_all(bench.docs)
        self.doc_vectors = model.encode(list(bench.docs.values()))
        self.alpha, self.rrf_weight, self.reranker, self.scaler = 0.9, 1.0, None, None
        self._cache: dict[str, Retrieved] = {}

    # --- stage 1: retrieve ---------------------------------------------------------------------------------------
    def retrieve(self, query: str) -> Retrieved:
        if query not in self._cache:
            dense = self.doc_vectors @ self.model.encode([query])[0]
            top = np.argsort(-dense)[: self.depth]
            self._cache[query] = Retrieved(self.bm25.search(query, self.depth),
                                           [(self.ids[i], float(dense[i])) for i in top], dense)
        return self._cache[query]

    # --- stage 2: fuse -------------------------------------------------------------------------------------------
    @staticmethod
    def _z(hits: list[tuple[str, float]]) -> dict[str, float]:
        scores = np.array([s for _, s in hits]) if hits else np.zeros(1)
        std = scores.std() or 1.0
        return {d: (s - scores.mean()) / std for d, s in hits}

    def fuse(self, r: Retrieved, method: str) -> Candidates:
        if method == "keyword":
            return [(d, {"bm25": s}) for d, s in r.keyword]
        if method == "dense":
            return [(d, {"dense": s}) for d, s in r.dense]
        kw = dict(r.keyword)
        if method == "rrf":
            scores: dict[str, float] = {}
            for weight, hits in ((self.rrf_weight, r.keyword), (1.0, r.dense)):
                for rank, (d, _) in enumerate(hits, start=1):
                    scores[d] = scores.get(d, 0.0) + weight / (60 + rank)
        elif method == "weighted":
            zk, zd = self._z(r.keyword), self._z(r.dense)
            fk, fd = min(zk.values(), default=0.0), min(zd.values(), default=0.0)
            scores = {d: self.alpha * zd.get(d, fd) + (1 - self.alpha) * zk.get(d, fk) for d in set(zk) | set(zd)}
        else:
            raise ValueError(method)
        ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        floor_k = min(kw.values(), default=0.0)
        return [(d, {"fused": s, "bm25": kw.get(d, floor_k), "dense": float(r.dense_all[self.position[d]])})
                for d, s in ordered]

    # --- stage 3: rerank ------------------------------------------------------------------------------------------
    def features(self, query: str, doc_id: str, signals: dict) -> list[float]:
        title = self.bench.docs[doc_id].split("\n", 1)[0].lower()
        q = set(WORD.findall(query.lower()))
        codes = CODE.findall(query.lower())
        return [signals.get("fused", 0.0), signals.get("bm25", 0.0), signals.get("dense", 0.0),
                float(any(c in self.bench.docs[doc_id].lower() for c in codes)),
                float(title.split(":")[0] in query.lower()),
                len(q & set(WORD.findall(title))) / max(1, len(q)),
                float(title.startswith("about ")), float(" or " in title)]

    def train_reranker(self, depth: int = 30) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        x, y = [], []
        for qid, text in self.bench.queries["train"]:
            for d, s in self.fuse(self.retrieve(text), "weighted")[:depth]:
                x.append(self.features(text, d, s))
                y.append(self.bench.qrels[qid].get(d, 0) == 2)
        self.scaler = StandardScaler().fit(np.array(x))
        self.reranker = LogisticRegression(max_iter=2000).fit(self.scaler.transform(np.array(x)), np.array(y))

    def rerank(self, query: str, candidates: Candidates) -> list[str]:
        x = self.scaler.transform(np.array([self.features(query, d, s) for d, s in candidates]))
        scores = self.reranker.predict_proba(x)[:, 1]
        return [candidates[i][0] for i in np.argsort(-scores, kind="stable")]

    # --- the whole thing --------------------------------------------------------------------------------------------
    def search(self, query: str, method: str = "weighted", rerank_depth: int | None = 20, k: int = 10) -> list[str]:
        candidates = self.fuse(self.retrieve(query), method)
        if rerank_depth and self.reranker is not None:
            head = self.rerank(query, candidates[:rerank_depth])
            return (head + [d for d, _ in candidates[rerank_depth:]])[:k]
        return [d for d, _ in candidates[:k]]

    def run(self, queries, **options) -> dict[str, list[str]]:
        return {qid: self.search(text, k=100, **options) for qid, text in queries}

    def tune(self, dev) -> None:
        ids = [q for q, _ in dev]
        score = lambda **o: evaluate(self.run(dev, rerank_depth=None, **o), self.bench.qrels, 10, ids)["ndcg@10"]
        best = []
        for a in np.round(np.arange(0, 1.01, 0.1), 2):
            self.alpha = float(a)
            best.append((score(method="weighted"), float(a)))
        self.alpha = max(best)[1]
        best = []
        for w in (1.0, 0.5, 0.2, 0.1, 0.05):
            self.rrf_weight = w
            best.append((score(method="rrf"), w))
        self.rrf_weight = max(best)[1]


def randomization_test(a: list[float], b: list[float], trials: int = 5000, seed: int = 0) -> float:
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    return (sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
                for _ in range(trials)) + 1) / (trials + 1)


def report(pipeline: Pipeline, test) -> list[tuple[str, dict, float]]:
    ids = [q for q, _ in test]
    bench = pipeline.bench
    configs = [("BM25 (code-aware)", {"method": "keyword", "rerank_depth": None}),
               ("embeddings", {"method": "dense", "rerank_depth": None}),
               (f"RRF, BM25 weight {pipeline.rrf_weight}", {"method": "rrf", "rerank_depth": None}),
               ("RRF, equal weights", {"method": "rrf", "rerank_depth": None, "_rrf": 1.0}),
               (f"weighted fusion, alpha {pipeline.alpha}", {"method": "weighted", "rerank_depth": None}),
               ("weighted fusion + reranker", {"method": "weighted", "rerank_depth": 20})]
    rows = []
    tuned = pipeline.rrf_weight
    for label, options in configs:
        pipeline.rrf_weight = options.pop("_rrf", tuned)
        pipeline._cache.clear()                    # time each configuration from scratch, retrieval included
        start = time.perf_counter()
        run = {qid: pipeline.search(text, k=100, **options) for qid, text in test}
        ms = (time.perf_counter() - start) / len(test) * 1000
        pipeline.rrf_weight = tuned
        scores = {"all": evaluate(run, bench.qrels, 10, ids)["ndcg@10"]}
        for kind in ("keyword", "paraphrase", "code"):
            scores[kind] = evaluate(run, bench.qrels, 10, [q for q in ids if bench.query_types[q] == kind])["ndcg@10"]
        scores["per_query"] = [s["ndcg@10"] for s in per_query(run, {q: bench.qrels[q] for q in ids}).values()]
        rows.append((label, scores, ms))
    return rows


if __name__ == "__main__":
    bench, model = load_benchmark(), CourseEmbedder.load()
    pipeline = Pipeline(bench, model)
    pipeline.tune(bench.queries["dev"])
    start = time.perf_counter()
    pipeline.train_reranker()
    print(f"tuned on dev: alpha {pipeline.alpha}, RRF BM25 weight {pipeline.rrf_weight}; "
          f"reranker trained in {time.perf_counter() - start:.1f} s")
    test = bench.queries["test"]
    rows = report(pipeline, test)
    print(f"\nnDCG@10 on {len(test)} test queries (products never used for training or tuning):")
    print(f"{'pipeline':32} {'all':>6} {'keyword':>8} {'paraphrase':>11} {'code':>6} {'ms/query':>9}")
    for label, s, ms in rows:
        print(f"{label:32} {s['all']:>6.3f} {s['keyword']:>8.3f} {s['paraphrase']:>11.3f} {s['code']:>6.3f} {ms:>9.2f}")
    final = rows[-1][1]["per_query"]
    print()
    for label, s, _ in rows[:2] + rows[4:5]:
        diff = (sum(final) - sum(s["per_query"])) / len(final)
        print(f"final pipeline vs {label}: {diff:+.3f}, p = {randomization_test(s['per_query'], final):.4f}")
