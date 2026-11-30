"""Lesson 7.6: what a vector database adds to a vector index: records, metadata filters, updates, persistence.

    uv run python tracks/07-search-and-retrieval/lessons/06-vector-databases/vector_store.py

A small in-process store, built to show the decisions every vector database makes:
how records are updated and deleted, how a filter combines with approximate
search, and how the store knows which embedding model made its vectors.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aicourse.embedder import CourseEmbedder
from aicourse.ireval import evaluate
from aicourse.searchdata import KINDS, load_benchmark

Filter = Callable[[dict], bool]


@dataclass
class Hit:
    id: str
    score: float
    metadata: dict


@dataclass
class VectorStore:
    """Records are (id, vector, metadata). Deletes are tombstones until `compact()` rewrites the arrays,
    which is how most stores make deletion cheap. An optional IVF index makes search approximate."""

    dim: int
    model: str                                       # the embedding model and version that made every vector
    ids: list[str] = field(default_factory=list)
    vectors: np.ndarray = None
    metadata: list[dict] = field(default_factory=list)
    alive: list[bool] = field(default_factory=list)
    position: dict[str, int] = field(default_factory=dict)
    centroids: np.ndarray | None = None
    lists: list[np.ndarray] | None = None

    def __post_init__(self) -> None:
        if self.vectors is None:
            self.vectors = np.zeros((0, self.dim), dtype=np.float32)

    def __len__(self) -> int:
        return sum(self.alive)

    # --- writes -----------------------------------------------------------------------------------------------------

    def upsert(self, ids: list[str], vectors: np.ndarray, metadata: list[dict]) -> None:
        """Insert new records; for an existing ID, tombstone the old record and append the new one."""
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim}-dimensional vectors, got {vectors.shape[1]}")
        for record_id in ids:
            if record_id in self.position:
                self.alive[self.position[record_id]] = False
        start = len(self.ids)
        self.ids += list(ids)
        self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])
        self.metadata += [dict(m) for m in metadata]
        self.alive += [True] * len(ids)
        for offset, record_id in enumerate(ids):
            self.position[record_id] = start + offset
        if self.lists is not None:                                  # keep the index current: assign new rows
            for row in range(start, len(self.ids)):
                nearest = int(np.argmax(self.centroids @ self.vectors[row]))
                self.lists[nearest] = np.append(self.lists[nearest], row)

    def delete(self, ids: list[str]) -> None:
        for record_id in ids:
            if record_id in self.position:
                self.alive[self.position.pop(record_id)] = False

    def compact(self) -> None:
        """Rewrite without tombstones. The index is rebuilt, as real stores do in the background."""
        keep = [i for i, a in enumerate(self.alive) if a]
        self.ids = [self.ids[i] for i in keep]
        self.vectors = self.vectors[keep]
        self.metadata = [self.metadata[i] for i in keep]
        self.alive = [True] * len(keep)
        self.position = {record_id: i for i, record_id in enumerate(self.ids)}
        if self.centroids is not None:
            self.build_index(len(self.centroids))

    # --- the index ---------------------------------------------------------------------------------------------------

    def build_index(self, n_lists: int, iterations: int = 10, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        centroids = self.vectors[rng.choice(len(self.vectors), n_lists, replace=False)].copy()
        for _ in range(iterations):
            assignment = (self.vectors @ centroids.T).argmax(axis=1)
            for c in range(n_lists):
                members = self.vectors[assignment == c]
                if len(members):
                    mean = members.mean(axis=0)
                    centroids[c] = mean / np.linalg.norm(mean)
        self.centroids = centroids
        assignment = (self.vectors @ centroids.T).argmax(axis=1)
        self.lists = [np.flatnonzero(assignment == c) for c in range(n_lists)]

    def _candidates(self, query: np.ndarray, nprobe: int | None) -> np.ndarray:
        if self.lists is None or nprobe is None:
            return np.arange(len(self.ids))
        nearest = np.argsort(-(self.centroids @ query))[:nprobe]
        return np.concatenate([self.lists[c] for c in nearest])

    # --- reads -----------------------------------------------------------------------------------------------------------

    def search(self, query: np.ndarray, k: int = 10, where: Filter | None = None, strategy: str = "pre",
               nprobe: int | None = None, overfetch: int = 1) -> list[Hit]:
        """Three ways to combine a filter with search:
        pre   apply the filter first, then search only matching records (exact over the subset);
        post  search approximately for k x overfetch candidates, then drop those failing the filter;
        index filter inside the approximate search: probed lists are searched for matching records only;
        adaptive  like index, but keep probing further lists until k matching records are found
              (what pgvector's iterative scan and filter-aware engines do)."""
        alive = np.array(self.alive, dtype=bool)
        if strategy == "pre":
            rows = np.array([i for i in range(len(self.ids)) if alive[i] and (where is None or where(self.metadata[i]))],
                            dtype=int)
        elif strategy == "adaptive":
            order = np.argsort(-(self.centroids @ query))
            chosen: list[int] = []
            for probed, c in enumerate(order, start=1):
                chosen += [i for i in self.lists[c] if alive[i] and (where is None or where(self.metadata[i]))]
                if probed >= (nprobe or 1) and len(chosen) >= k:
                    break
            rows = np.array(chosen, dtype=int)
        elif strategy in ("post", "index"):
            rows = self._candidates(query, nprobe)
            rows = rows[alive[rows]]
            if strategy == "index" and where is not None:
                rows = np.array([i for i in rows if where(self.metadata[i])], dtype=int)
        else:
            raise ValueError(strategy)
        if len(rows) == 0:
            return []
        scores = self.vectors[rows] @ query
        order = np.argsort(-scores)[: k * overfetch if strategy == "post" else k]
        hits = [Hit(self.ids[rows[i]], float(scores[i]), self.metadata[rows[i]]) for i in order]
        if strategy == "post" and where is not None:
            hits = [h for h in hits if where(h.metadata)]
        return hits[:k]

    # --- persistence ----------------------------------------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "records.json").write_text(json.dumps(
            {"dim": self.dim, "model": self.model, "ids": self.ids, "metadata": self.metadata, "alive": self.alive}))

    @classmethod
    def load(cls, directory: Path, expected_model: str) -> VectorStore:
        records = json.loads((directory / "records.json").read_text())
        if records["model"] != expected_model:
            raise ValueError(f"store was built with {records['model']!r}, not {expected_model!r}: "
                             "vectors from different models cannot be compared; re-embed")
        store = cls(records["dim"], records["model"], records["ids"], np.load(directory / "vectors.npy"),
                    records["metadata"], records["alive"])
        store.position = {record_id: i for i, record_id in enumerate(store.ids) if store.alive[i]}
        return store


# --- The benchmark as records -------------------------------------------------------------------------------------------

def doc_metadata(bench) -> dict[str, dict]:
    """Product, device kind and page type for every document, as a catalogue would store them."""
    products = {p.name: p for p in bench.products}
    meta = {}
    for doc_id, text in bench.docs.items():
        title = text.split("\n", 1)[0]
        if title.startswith("About "):
            meta[doc_id] = {"type": "general", "product": None, "kind": None, "tenant": "shared"}
        elif " or " in title:
            meta[doc_id] = {"type": "comparison", "product": None, "kind": None, "tenant": "shared"}
        else:
            name = title.split(":")[0]
            meta[doc_id] = {"type": "article", "product": name, "kind": name.split()[-1],
                            "tenant": f"tenant-{products[name].code[:2].lower()}"}
    return meta


def build_store(bench, model: CourseEmbedder, n_lists: int | None = None) -> VectorStore:
    meta = doc_metadata(bench)
    store = VectorStore(model.dim, "course-embedder-v1")
    ids = list(bench.docs)
    store.upsert(ids, model.encode(list(bench.docs.values())), [meta[i] for i in ids])
    if n_lists:
        store.build_index(n_lists)
    return store


def filtered_experiment(bench, model: CourseEmbedder, n_lists: int = 32, nprobe: int = 4) -> list[tuple]:
    """For filters of decreasing selectivity, how many of k = 10 requested results come back, and how many
    of the true top 10 matching documents they include."""
    store = build_store(bench, model, n_lists)
    queries = bench.queries["test"]
    qvecs = model.encode([t for _, t in queries])
    filters = [("articles only", lambda m: m["type"] == "article"),
               ("one kind of device", lambda m: m["kind"] == "watch"),
               ("one product", None)]
    rows = []
    for label, base in filters:
        for strategy, overfetch in (("pre", 1), ("post", 1), ("post", 10), ("index", 1), ("adaptive", 1)):
            returned = recall = 0.0
            for (qid, text), q in zip(queries, qvecs):
                where = base
                if where is None:                                   # the product the query is about
                    product = next(p.name for p in bench.products if p.name in text or p.code in text)
                    where = lambda m, product=product: m["product"] == product
                truth = {h.id for h in store.search(q, 10, where, "pre")}
                hits = store.search(q, 10, where, strategy, nprobe=nprobe, overfetch=overfetch)
                returned += len(hits)
                recall += len({h.id for h in hits} & truth) / max(1, len(truth))
            label_strategy = f"{strategy}" + (f", fetch {10 * overfetch}" if strategy == "post" else "")
            rows.append((label, label_strategy, returned / len(queries), recall / len(queries)))
    return rows


# --- The same ideas in real databases ---------------------------------------------------------------------------------------

PGVECTOR = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE articles (id text PRIMARY KEY, tenant text NOT NULL, kind text, body text,
                       embedding vector(128) NOT NULL, model text NOT NULL);
CREATE INDEX ON articles USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 200);
CREATE INDEX ON articles (tenant);
SET hnsw.ef_search = 100;
SET hnsw.iterative_scan = relaxed_order;   -- keep scanning when a filter removes candidates
SELECT id, 1 - (embedding <=> $1) AS score FROM articles
WHERE tenant = $2 AND kind = 'watch' ORDER BY embedding <=> $1 LIMIT 10;
"""
QDRANT = """
from qdrant_client import QdrantClient, models
client = QdrantClient(url="http://localhost:6333")
client.create_collection("articles", vectors_config=models.VectorParams(size=128, distance=models.Distance.COSINE))
client.create_payload_index("articles", field_name="tenant", field_schema="keyword")   # filter-aware search
hits = client.query_points("articles", query=query_vector, limit=10, query_filter=models.Filter(
    must=[models.FieldCondition(key="tenant", match=models.MatchValue(value=tenant))])).points
"""


if __name__ == "__main__":
    bench, model = load_benchmark(), CourseEmbedder.load()
    store = build_store(bench, model)
    test = bench.queries["test"]
    run = {qid: [h.id for h in store.search(q, 10)] for (qid, _), q in zip(test, model.encode([t for _, t in test]))}
    print(f"{len(store)} records; unfiltered exact search nDCG@10 {evaluate(run, bench.qrels, 10, [q for q, _ in test])['ndcg@10']:.3f}")

    print(f"\nfiltered search, k = 10, IVF with 32 lists and 4 probed for the approximate strategies:")
    print(f"{'filter':22} {'strategy':16} {'results returned':>17} {'recall of true top 10':>22}")
    for label, strategy, returned, recall in filtered_experiment(bench, model):
        print(f"{label:22} {strategy:16} {returned:>17.1f} {recall:>22.3f}")

    first = store.ids[0]
    store.delete([first])
    store.upsert(["new-1"], model.encode(["Nova phone: factory reset\nHold the button for ten seconds."]),
                 [{"type": "article", "product": "Nova phone", "kind": "phone", "tenant": "tenant-no"}])
    print(f"\nafter one delete and one insert: {len(store)} live records, {len(store.ids)} stored rows")
    store.compact()
    print(f"after compaction: {len(store)} live records, {len(store.ids)} stored rows")
    print(f"kinds in the catalogue: {', '.join(KINDS)}")
