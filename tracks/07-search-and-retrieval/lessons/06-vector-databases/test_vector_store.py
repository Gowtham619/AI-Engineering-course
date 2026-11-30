import numpy as np
import pytest

from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import load_benchmark
from vector_store import PGVECTOR, QDRANT, VectorStore, build_store, doc_metadata, filtered_experiment


def unit(rows):
    v = np.array(rows, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def small():
    store = VectorStore(2, "test-model")
    store.upsert(["a", "b", "c"], unit([[1, 0], [0.9, 0.1], [0, 1]]),
                 [{"colour": "red"}, {"colour": "blue"}, {"colour": "red"}])
    return store


def test_search_and_filters(small):
    q = unit([[1, 0]])[0]
    assert [h.id for h in small.search(q, 2)] == ["a", "b"]
    assert [h.id for h in small.search(q, 2, where=lambda m: m["colour"] == "red")] == ["a", "c"]
    assert small.search(q, 2, where=lambda m: m["colour"] == "green") == []
    with pytest.raises(ValueError):
        small.search(q, 2, strategy="magic")


def test_upsert_replaces_and_delete_tombstones(small):
    small.upsert(["a"], unit([[0, 1]]), [{"colour": "red"}])
    assert len(small) == 3 and len(small.ids) == 4
    assert small.search(unit([[0, 1]])[0], 1)[0].id in ("a", "c")
    small.delete(["b", "missing"])
    assert len(small) == 2 and "b" not in [h.id for h in small.search(unit([[1, 0]])[0], 5)]
    small.compact()
    assert len(small.ids) == 2 == len(small) and small.vectors.shape == (2, 2)
    with pytest.raises(ValueError):
        small.upsert(["x"], np.zeros((1, 3), dtype=np.float32), [{}])


def test_persistence_refuses_vectors_from_another_model(small, tmp_path):
    small.save(tmp_path / "store")
    loaded = VectorStore.load(tmp_path / "store", "test-model")
    assert loaded.ids == small.ids and np.allclose(loaded.vectors, small.vectors)
    with pytest.raises(ValueError, match="re-embed"):
        VectorStore.load(tmp_path / "store", "another-model")


@pytest.fixture(scope="module")
def bench_store():
    bench, model = load_benchmark(), CourseEmbedder.load()
    return bench, model, build_store(bench, model, n_lists=32)


def test_metadata(bench_store):
    bench, _, _ = bench_store
    meta = doc_metadata(bench)
    types = {m["type"] for m in meta.values()}
    assert types == {"article", "general", "comparison"}
    assert sum(m["type"] == "article" for m in meta.values()) == 600


def test_index_stays_current_after_inserts(bench_store):
    _, model, store = bench_store
    v = model.encode(["Zz test: battery life\nunique text"])
    store.upsert(["zz-new"], v, [{"type": "article", "product": "Zz", "kind": "phone", "tenant": "t"}])
    assert sum(len(l) for l in store.lists) == len(store.ids)
    assert store.search(v[0], 1, strategy="adaptive", nprobe=1)[0].id == "zz-new"
    store.delete(["zz-new"])


def test_post_filtering_starves_selective_filters(bench_store):
    bench, model, _ = bench_store
    rows = {(f, s): (returned, recall) for f, s, returned, recall in filtered_experiment(bench, model)}
    assert rows[("one product", "pre")] == (10.0, 1.0)
    assert rows[("one product", "post, fetch 10")][0] < 3
    assert rows[("one kind of device", "adaptive")][0] == 10.0
    assert rows[("articles only", "post, fetch 100")][1] > rows[("articles only", "post, fetch 10")][1]


def test_reference_configs_mention_the_key_settings():
    assert "hnsw" in PGVECTOR and "iterative_scan" in PGVECTOR and "WHERE tenant" in PGVECTOR
    assert "create_payload_index" in QDRANT
