from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import load_benchmark
from vector_store import build_store
from vector_store_solutions import TenantStore, planned_search


def test_planner_and_tenants():
    bench, model = load_benchmark(), CourseEmbedder.load()
    store = build_store(bench, model, n_lists=16)
    q = model.encode(["battery life of the Lumen laptop"])[0]
    plan, hits = planned_search(store, q, 10, lambda m: m["product"] == "Lumen laptop", exact_below=100)
    assert plan.startswith("exact") and len(hits) == 10
    plan, hits = planned_search(store, q, 10, None, exact_below=100)
    assert plan.startswith("approximate") and len(hits) == 10
    for tenant in {m["tenant"] for m in store.metadata}:
        assert all(h.metadata["tenant"] in (tenant, "shared") for h in TenantStore(store).search(tenant, q, 20))
