import numpy as np
import pytest

from aicourse.searchdata import load_benchmark
from embeddings import LSA, Vocabulary, by_type, dense_run, hard_negative_for, training_pairs, words


@pytest.fixture(scope="module")
def bench():
    return load_benchmark()


def test_lsa_vectors_are_unit_length_and_deterministic(bench):
    texts = list(bench.docs.values())[:200]
    a, b = LSA(texts, dim=16), LSA(texts, dim=16)
    v = a.encode(texts[:5])
    assert v.shape == (5, 16) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert np.allclose(np.abs(v), np.abs(b.encode(texts[:5])))       # SVD signs may flip; magnitudes may not
    assert np.allclose(a.encode(["zzzz qqqq"]), 0) or np.isfinite(a.encode(["zzzz qqqq"])).all()


def test_dense_run_is_exact_cosine_search():
    rng = np.random.default_rng(0)
    docs = rng.normal(size=(50, 8))
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    encode = lambda texts: docs[[int(t) for t in texts]]
    run = dense_run([f"d{i}" for i in range(50)], docs, [("q", "7")], encode, k=3)
    assert run["q"][0] == "d7"
    expected = [f"d{i}" for i in np.argsort(-(docs @ docs[7]))[:3]]
    assert run["q"] == expected


def test_vocabulary_hashes_unseen_words_consistently():
    vocab = Vocabulary(["battery life battery life", "warranty warranty"], min_count=2, buckets=16)
    assert vocab.encode("battery") == [vocab.ids["battery"]]
    unseen = vocab.encode("LU-7064")
    assert unseen == vocab.encode("lu 7064") and all(i > len(vocab.ids) for i in unseen)
    assert vocab.encode("") == [0] and len(vocab) == len(vocab.ids) + 17


def test_training_pairs_and_hard_negatives(bench):
    pairs = training_pairs(bench)
    assert len(pairs) == len(bench.queries["train"])
    query, doc = pairs[0]
    negative = hard_negative_for(bench, doc)
    assert negative != doc and bench.docs[negative].split(":")[0] == bench.docs[doc].split(":")[0]
    assert words("LU-7064 Battery") == ["lu", "7064", "battery"]


def test_biencoder_learns_paraphrases_from_other_products(bench):
    pytest.importorskip("torch")
    from aicourse.bm25 import BM25
    from embeddings import train_biencoder

    encode, losses, _, _ = train_biencoder(bench, steps=250)
    assert np.mean(losses[-20:]) < 0.3 * np.mean(losses[:20])
    test = bench.queries["test"]
    dense = by_type(bench, dense_run(list(bench.docs), encode(list(bench.docs.values())), test, encode), test)
    keyword = by_type(bench, BM25().add_all(bench.docs).run(test), test)
    assert dense["paraphrase"] > keyword["paraphrase"] + 0.3
    vectors = encode(["battery life", "charge duration", "warranty"])
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]           # learned synonyms are close
