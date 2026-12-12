"""Lesson 7.8: reranking. Retrieve a candidate list cheaply, then order it with a slower, more accurate model.

    uv run --group dl python tracks/07-search-and-retrieval/lessons/08-reranking/reranking.py

First stage: weighted hybrid retrieval from lesson 7.7 (BM25 + the course embedding model), top 50.
Rerankers:
  features      logistic regression over query-document signals (learning to rank; scikit-learn)
  late interaction  ColBERT-style MaxSim over the course model's token vectors (numpy, not retrained)
  cross-encoder a small transformer that reads query and document together, trained here (PyTorch)
  LLM           a prompt that asks a model to order the candidates (interface; offline with a mock)
Training uses the train products only; results are on the test products.
"""
from __future__ import annotations

import re
import time

import numpy as np

from aicourse.bm25 import BM25
from aicourse.embedder import CourseEmbedder
from aicourse.ireval import evaluate
from aicourse.llm import LLM, LLMError
from aicourse.searchdata import Benchmark, load_benchmark

CODE = re.compile(r"\b[a-z]{2}-\d{4}\b")
WORD = re.compile(r"[a-z0-9]+")


# --- First stage ------------------------------------------------------------------------------------------------------

class FirstStage:
    """Weighted hybrid retrieval (lesson 7.7): z-scored BM25 and cosine scores, 0.1 and 0.9."""

    def __init__(self, bench: Benchmark, model: CourseEmbedder, alpha: float = 0.9) -> None:
        self.bench, self.model, self.alpha = bench, model, alpha
        self.ids = list(bench.docs)
        self.bm25 = BM25().add_all(bench.docs)
        self.doc_vectors = model.encode(list(bench.docs.values()))

    def candidates(self, query: str, depth: int = 50) -> list[tuple[str, dict]]:
        """The top `depth` documents with the signals a reranker may use."""
        kw = dict(self.bm25.search(query, 200))
        dense = self.doc_vectors @ self.model.encode([query])[0]
        top_dense = np.argsort(-dense)[:200]
        pool = set(kw) | {self.ids[i] for i in top_dense}
        kw_values = np.array(list(kw.values()) or [0.0])
        dn_values = dense[top_dense]
        z = lambda v, values: (v - values.mean()) / (values.std() or 1.0)
        scored = []
        for d in pool:
            k_raw = kw.get(d, kw_values.min())
            d_raw = float(dense[self.ids.index(d)])
            fused = self.alpha * z(d_raw, dn_values) + (1 - self.alpha) * z(k_raw, kw_values)
            scored.append((d, {"bm25": k_raw, "dense": d_raw, "fused": fused}))
        scored.sort(key=lambda pair: (-pair[1]["fused"], pair[0]))
        return scored[:depth]


# --- Reranker 1: learning to rank over features ---------------------------------------------------------------------------

def features(query: str, doc: str, signals: dict) -> list[float]:
    """Signals a reranker can combine better than a fixed formula: retrieval scores, an exact identifier match,
    overlap with the title, and whether the query names the product in the document's title."""
    q_words, title = set(WORD.findall(query.lower())), doc.split("\n", 1)[0].lower()
    t_words = set(WORD.findall(title))
    codes = CODE.findall(query.lower())
    return [signals["bm25"], signals["dense"], signals["fused"],
            float(any(c in doc.lower() for c in codes)),
            len(q_words & t_words) / max(1, len(q_words)),
            float(title.split(":")[0] in query.lower()),
            float(title.startswith("about ")), float(" or " in title)]


def training_examples(bench: Benchmark, stage: FirstStage, split: str = "train", depth: int = 50):
    x, y = [], []
    for qid, text in bench.queries[split]:
        for doc, signals in stage.candidates(text, depth):
            x.append(features(text, bench.docs[doc], signals))
            y.append(bench.qrels[qid].get(doc, 0))
    return np.array(x), np.array(y)


class FeatureReranker:
    def __init__(self, bench: Benchmark, stage: FirstStage) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        x, y = training_examples(bench, stage)
        self.scaler = StandardScaler().fit(x)
        # Predict "is it the answer": expected gain is what nDCG rewards, and grade 2 carries most of it.
        self.model = LogisticRegression(max_iter=2000).fit(self.scaler.transform(x), y == 2)
        self.bench = bench

    def rerank(self, query: str, candidates: list[tuple[str, dict]]) -> list[str]:
        x = np.array([features(query, self.bench.docs[d], s) for d, s in candidates])
        scores = self.model.predict_proba(self.scaler.transform(x))[:, 1]
        return [candidates[i][0] for i in np.argsort(-scores, kind="stable")]


# --- Reranker 2: late interaction --------------------------------------------------------------------------------------------

class LateInteraction:
    """ColBERT's MaxSim: for every query token, its best similarity to any document token; sum over the query.
    Token vectors are precomputed for every document, so scoring is a small matrix product per candidate.
    The course model was trained for pooled vectors, not for MaxSim; ColBERT models are trained for it."""

    def __init__(self, bench: Benchmark, model: CourseEmbedder) -> None:
        self.model = model
        self.doc_tokens = {d: model.token_vectors(t) for d, t in bench.docs.items()}

    def score(self, query: str, doc_id: str) -> float:
        return float((self.model.token_vectors(query) @ self.doc_tokens[doc_id].T).max(axis=1).sum())

    def rerank(self, query: str, candidates: list[tuple[str, dict]]) -> list[str]:
        scores = [self.score(query, d) for d, _ in candidates]
        return [candidates[i][0] for i in np.argsort(-np.array(scores), kind="stable")]


# --- Reranker 3: a cross-encoder ----------------------------------------------------------------------------------------------

class CrossEncoder:
    """Reads "[query] SEP [document]" as one sequence through a small bidirectional transformer (lesson 5.4) and
    outputs one relevance score. Every query word can attend to every document word, which is what a
    bi-encoder cannot do. Trained listwise: softmax over each query's candidates, the answer as the target.

    Each token also carries an exact-match flag: does it occur on the other side? Without it, a transformer
    trained from scratch on a few hundred queries memorizes product names instead of learning to check them;
    pretrained cross-encoders learn matching from huge data instead."""

    def __init__(self, bench: Benchmark, stage: FirstStage, model: CourseEmbedder, steps: int = 600, depth: int = 20,
                 dim: int = 128, batch_queries: int = 8, lr: float = 1e-3, pretrained: bool = True,
                 seed: int = 0) -> None:
        import torch
        from torch import nn

        torch.manual_seed(seed)
        self.bench, self.tokenizer, self.torch = bench, model, torch
        vocab = len(model.vocab) + model.buckets + 3
        self.sep, self.cls = vocab - 2, vocab - 1

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab, dim, padding_idx=0)
                self.position = nn.Embedding(128, dim)
                self.segment = nn.Embedding(2, dim)
                self.match = nn.Embedding(2, dim)      # does this token also appear on the other side?
                layer = nn.TransformerEncoderLayer(dim, 4, 4 * dim, dropout=0.0, batch_first=True, norm_first=True)
                self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
                self.out = nn.Linear(dim, 1)

            def forward(self, ids, segments, matches):
                positions = torch.arange(ids.shape[1]).unsqueeze(0)
                x = self.embed(ids) + self.position(positions) + self.segment(segments) + self.match(matches)
                x = self.encoder(x, src_key_padding_mask=ids == 0)
                return self.out(x[:, 0]).squeeze(-1)                 # the CLS position summarizes the pair

        self.net = Net()
        if pretrained:
            # Transfer: start the word vectors from the course embedding model, which already learned which words
            # mean the same thing. Real cross-encoders start from a pretrained encoder for the same reason.
            if dim != model.dim:
                raise ValueError(f"pretrained word vectors need dim = {model.dim}")
            with torch.no_grad():
                self.net.embed.weight[: len(model.embedding)] = torch.tensor(model.embedding)
        rng = np.random.default_rng(seed)
        groups = []
        for qid, text in bench.queries["train"]:
            cands = [d for d, _ in stage.candidates(text, depth)]
            answer = next(d for d, g in bench.qrels[qid].items() if g == 2)
            if answer not in cands:
                cands = [answer] + cands[:-1]
            groups.append((text, cands, cands.index(answer)))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=0.01)
        self.losses = []
        for _ in range(steps):
            loss = 0.0
            for g in rng.choice(len(groups), batch_queries, replace=False):     # several queries per step
                text, cands, target = groups[g]
                scores = self.net(*self.encode_pairs(text, cands))
                loss = loss + nn.functional.cross_entropy(scores.unsqueeze(0), torch.tensor([target])) / batch_queries
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.losses.append(loss.item())
        self.net.eval()

    def encode_pairs(self, query: str, doc_ids: list[str]):
        q = [i for i in self.tokenizer.token_ids(query) if i][:24]
        rows, segs, matches = [], [], []
        for d in doc_ids:
            doc = [i for i in self.tokenizer.token_ids(self.bench.docs[d]) if i][:100]
            rows.append([self.cls] + q + [self.sep] + doc)
            segs.append([0] * (len(q) + 2) + [1] * len(doc))
            in_doc, in_query = set(doc), set(q)
            matches.append([0] + [int(t in in_doc) for t in q] + [0] + [int(t in in_query) for t in doc])
        width = max(map(len, rows))
        pad = lambda r: r + [0] * (width - len(r))
        return tuple(self.torch.tensor([pad(r) for r in table]) for table in (rows, segs, matches))

    def rerank(self, query: str, candidates: list[tuple[str, dict]]) -> list[str]:
        ids = [d for d, _ in candidates]
        with self.torch.no_grad():
            scores = self.net(*self.encode_pairs(query, ids)).numpy()
        return [ids[i] for i in np.argsort(-scores, kind="stable")]


# --- Reranker 4: an LLM ----------------------------------------------------------------------------------------------------

def llm_rerank(llm: LLM, query: str, candidates: list[tuple[str, str]], k: int = 10) -> list[str]:
    """Show the model numbered candidates and ask for the most relevant first. Parse defensively: keep valid
    numbers in order, drop duplicates and inventions, and append anything it left out in the original order."""
    listing = "\n".join(f"[{i + 1}] {text[:300]}" for i, (_, text) in enumerate(candidates))
    prompt = (f"Query: {query}\n\nCandidates:\n{listing}\n\nList the numbers of the {k} candidates that best answer "
              f"the query, most relevant first, separated by commas. Reply with the numbers only.")
    try:
        reply = llm.complete([{"role": "user", "content": prompt}], max_tokens=100).text
    except LLMError:
        return [d for d, _ in candidates]
    order = []
    for token in re.findall(r"\d+", reply):
        i = int(token) - 1
        if 0 <= i < len(candidates) and candidates[i][0] not in order:
            order.append(candidates[i][0])
    return order + [d for d, _ in candidates if d not in order]


# --- The experiment -----------------------------------------------------------------------------------------------------------

def evaluate_reranker(bench: Benchmark, stage: FirstStage, rerank, queries, depth: int = 50) -> tuple[dict, float]:
    run, start = {}, time.perf_counter()
    for qid, text in queries:
        cands = stage.candidates(text, depth)
        ordered = rerank(text, cands) if rerank else [d for d, _ in cands]
        run[qid] = ordered
    seconds = (time.perf_counter() - start) / len(queries)
    out = {"all": evaluate(run, bench.qrels, 10, [q for q, _ in queries])["ndcg@10"]}
    for kind in ("keyword", "paraphrase", "code"):
        out[kind] = evaluate(run, bench.qrels, 10, [q for q, _ in queries if bench.query_types[q] == kind])["ndcg@10"]
    out["answer_recall@50"] = evaluate(run, bench.qrels, 50, [q for q, _ in queries])["answer_recall@50"]
    return out, seconds


if __name__ == "__main__":
    bench, model = load_benchmark(), CourseEmbedder.load()
    stage = FirstStage(bench, model)
    test = bench.queries["test"]
    rerankers = {"first stage only (hybrid)": None}
    start = time.perf_counter()
    rerankers["features + logistic regression"] = FeatureReranker(bench, stage).rerank
    print(f"feature reranker trained in {time.perf_counter() - start:.1f} s")
    rerankers["late interaction (MaxSim)"] = LateInteraction(bench, model).rerank
    try:
        import torch  # noqa: F401
        start = time.perf_counter()
        cross = CrossEncoder(bench, stage, model)
        print(f"cross-encoder trained in {time.perf_counter() - start:.1f} s, loss {np.mean(cross.losses[:20]):.2f} -> "
              f"{np.mean(cross.losses[-50:]):.2f}")
        rerankers["cross-encoder"] = cross.rerank
    except ImportError:
        print("PyTorch not installed: skipping the cross-encoder (uv sync --group dl)")

    print(f"\nreranking the top 50 for {len(test)} test queries:")
    print(f"{'reranker':32} {'nDCG@10':>8} {'keyword':>8} {'paraphrase':>11} {'code':>6} {'ms/query':>9}")
    for label, rerank in rerankers.items():
        r, seconds = evaluate_reranker(bench, stage, rerank, test)
        print(f"{label:32} {r['all']:>8.3f} {r['keyword']:>8.3f} {r['paraphrase']:>11.3f} {r['code']:>6.3f} "
              f"{seconds * 1000:>9.2f}")
    print(f"answer in the top 50 (the ceiling for any reranker): {r['answer_recall@50']:.3f}")
