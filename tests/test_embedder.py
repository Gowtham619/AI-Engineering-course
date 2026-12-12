import numpy as np

from aicourse.embedder import DEFAULT_PATH, CourseEmbedder, _gelu
from aicourse.ireval import evaluate
from aicourse.searchdata import load_benchmark


def test_model_file_ships_with_the_package():
    assert DEFAULT_PATH.exists() and DEFAULT_PATH.stat().st_size < 1_000_000


def test_vectors_are_unit_length_and_deterministic():
    model = CourseEmbedder.load()
    v = model.encode(["battery life of the Nova phone", "", "LU-7064"])
    assert v.shape == (3, model.dim) and np.allclose(np.linalg.norm(v[[0, 2]], axis=1), 1)
    assert np.allclose(v, CourseEmbedder.load().encode(["battery life of the Nova phone", "", "LU-7064"]))
    assert model.token_ids("LU-7064") == model.token_ids("lu 7064")


def test_learned_synonyms_are_close():
    v = CourseEmbedder.load().encode(["battery life", "charge duration", "warranty"])
    assert v[0] @ v[1] > v[0] @ v[2]


def test_published_quality_on_unseen_products():
    bench, model = load_benchmark(), CourseEmbedder.load()
    ids, test = list(bench.docs), bench.queries["test"]
    top = np.argsort(-(model.encode([t for _, t in test]) @ model.encode(list(bench.docs.values())).T), axis=1)[:, :10]
    run = {q: [ids[j] for j in row] for (q, _), row in zip(test, top)}
    assert abs(evaluate(run, bench.qrels, 10, [q for q, _ in test])["ndcg@10"] - 0.722) < 0.005


def test_gelu_matches_its_definition():
    assert _gelu(np.array([0.0]))[0] == 0 and abs(_gelu(np.array([3.0]))[0] - 2.996) < 0.01


def test_token_vectors_are_unit_length_per_token():
    model = CourseEmbedder.load()
    t = model.token_vectors("battery life of the LU-7064")
    assert t.shape == (6, model.dim) and np.allclose(np.linalg.norm(t, axis=1), 1)
    assert model.token_vectors("").shape == (1, model.dim)
