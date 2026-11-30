"""Solutions for lesson 7.6.

    uv run python tracks/07-search-and-retrieval/lessons/06-vector-databases/vector_store_solutions.py
"""
from __future__ import annotations

import time

import numpy as np

from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import load_benchmark
from vector_store import Filter, Hit, VectorStore, build_store


# 1. A query planner ----------------------------------------------------------------------------------------------------

def planned_search(store: VectorStore, query: np.ndarray, k: int, where: Filter | None,
                   exact_below: int = 2000, nprobe: int = 4) -> tuple[str, list[Hit]]:
    """Count matching records (a real database estimates this from statistics). If few match, search them
    exactly: small and perfect. Otherwise use the approximate index with adaptive probing."""
    matching = len(store) if where is None else sum(1 for i, m in enumerate(store.metadata)
                                                    if store.alive[i] and where(m))
    if matching <= exact_below or store.lists is None:
        return "exact over filtered subset", store.search(query, k, where, "pre")
    return "approximate, adaptive", store.search(query, k, where, "adaptive", nprobe=nprobe)


# 2. Tenant isolation ----------------------------------------------------------------------------------------------------

class TenantStore:
    """Every search is scoped to one tenant by construction: the caller cannot forget the filter.
    The filter is also applied to results a second time, so an index bug cannot leak another tenant's data."""

    def __init__(self, store: VectorStore) -> None:
        self.store = store

    def search(self, tenant: str, query: np.ndarray, k: int = 10) -> list[Hit]:
        allowed = {tenant, "shared"}
        hits = self.store.search(query, k, lambda m: m["tenant"] in allowed, "pre")
        assert all(h.metadata["tenant"] in allowed for h in hits)
        return hits


if __name__ == "__main__":
    bench, model = load_benchmark(), CourseEmbedder.load()
    store = build_store(bench, model, n_lists=32)
    queries = model.encode([t for _, t in bench.queries["test"][:100]])
    for label, where in (("no filter", None), ("articles only", lambda m: m["type"] == "article"),
                         ("one product", lambda m: m["product"] == "Lumen laptop")):
        start = time.perf_counter()
        plans = [planned_search(store, q, 10, where, exact_below=100)[0] for q in queries]
        print(f"{label:14} plan: {plans[0]:28} {(time.perf_counter() - start) / len(queries) * 1000:.2f} ms per query")
    tenants = TenantStore(store)
    hits = tenants.search("tenant-lu", queries[0])
    print("tenant search returned tenants:", sorted({h.metadata['tenant'] for h in hits}))
