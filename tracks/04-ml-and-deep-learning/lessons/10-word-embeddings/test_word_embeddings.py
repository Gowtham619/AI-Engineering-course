import numpy as np
import pytest

from word_embeddings import (ANIMALS, FOODS, Embeddings, build_vocabulary, cooccurrence_matrix,
                             make_corpus, ppmi, skipgram_pairs, svd_embeddings, train_skipgram)

ANALOGIES = [("man", "king", "woman", "queen"), ("king", "queen", "prince", "princess"),
             ("man", "boy", "woman", "girl"), ("boy", "prince", "girl", "princess")]


@pytest.fixture(scope="module")
def data():
    sentences = make_corpus(6_000)
    words, index, counts = build_vocabulary(sentences)
    return sentences, words, index, counts, skipgram_pairs(sentences, index)


@pytest.fixture(scope="module")
def skipgram(data):
    _, words, _, counts, pairs = data
    vectors, losses = train_skipgram(pairs, counts)
    return Embeddings(vectors, words), losses


@pytest.fixture(scope="module")
def counted(data):
    _, words, _, _, pairs = data
    return Embeddings(svd_embeddings(ppmi(cooccurrence_matrix(pairs, len(words))), 24), words)


def test_vocabulary_is_sorted_by_frequency(data):
    _, words, index, counts, _ = data
    assert words[0] == "the" and index["the"] == 0
    assert list(counts) == sorted(counts, reverse=True)
    assert {"king", "queen", "cat", "bread"} <= set(words)


def test_skipgram_pairs_for_one_sentence():
    index = {"the": 0, "cat": 1, "sat": 2, "down": 3}
    pairs = skipgram_pairs([["the", "cat", "sat", "down"]], index, window=1)
    assert pairs.tolist() == [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]
    assert len(skipgram_pairs([["the", "cat", "sat", "down"]], index, window=2)) == 10


def test_cooccurrence_and_ppmi():
    pairs = np.array([[0, 1], [0, 1], [1, 0], [1, 0], [0, 2], [2, 0]])
    counts = cooccurrence_matrix(pairs, 3)
    assert counts.tolist() == [[0, 2, 1], [2, 0, 0], [1, 0, 0]]
    weights = ppmi(counts)
    assert (weights >= 0).all() and weights[1, 2] == 0            # never co-occurred: zero
    assert weights[0, 1] > 0


def test_ppmi_downweights_words_that_occur_with_everything(data):
    _, words, index, _, pairs = data
    counts = cooccurrence_matrix(pairs, len(words))
    weights = ppmi(counts)
    cat, the, chases = index["cat"], index["the"], index["chases"]
    assert counts[cat, the] > 2 * counts[cat, chases]             # "the" is by far the more frequent neighbour
    assert weights[cat, chases] > weights[cat, the]               # but "chases" is the more informative one


@pytest.mark.parametrize("method", ["skipgram", "counted"])
def test_similar_words_end_up_close(method, request):
    emb = request.getfixturevalue(method)
    emb = emb[0] if isinstance(emb, tuple) else emb
    assert set(emb.most_similar("cat")) == set(ANIMALS) - {"cat"}
    assert set(emb.most_similar("bread")) == set(FOODS) - {"bread"}
    assert emb.similarity("cat", "dog") > emb.similarity("cat", "bread") + 0.3
    assert emb.similarity("king", "queen") > emb.similarity("king", "soup")


@pytest.mark.parametrize("method", ["skipgram", "counted"])
def test_analogies_are_solved_by_vector_arithmetic(method, request):
    emb = request.getfixturevalue(method)
    emb = emb[0] if isinstance(emb, tuple) else emb
    for a, b, c, expected in ANALOGIES:
        assert emb.analogy(a, b, c) == [expected], (a, b, c)


def test_the_gender_offset_is_the_same_direction_across_pairs(skipgram):
    emb, _ = skipgram
    offset = lambda male, female: emb.unit[emb.index[female]] - emb.unit[emb.index[male]]
    cosine = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    assert cosine(offset("king", "queen"), offset("man", "woman")) > 0.5
    assert cosine(offset("king", "queen"), offset("boy", "girl")) > 0.5
    assert abs(cosine(offset("king", "queen"), offset("cat", "bread"))) < 0.5   # an unrelated difference


def test_training_reduces_the_loss(skipgram):
    _, losses = skipgram
    assert losses[-1] < losses[0]


def test_embeddings_are_reproducible(data):
    _, words, _, counts, pairs = data
    a, _ = train_skipgram(pairs[:20_000], counts, epochs=1, seed=3)
    b, _ = train_skipgram(pairs[:20_000], counts, epochs=1, seed=3)
    assert np.array_equal(a, b) and a.shape == (len(words), 24)
