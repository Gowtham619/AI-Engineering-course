import numpy as np
import pytest

from word_embeddings import (Embeddings, build_vocabulary, cooccurrence_matrix, make_corpus, ppmi,
                             skipgram_pairs, svd_embeddings)
from word_embeddings_solutions import (analogy_accuracy, concept_direction, most_similar_sentence,
                                       projection, remove_direction, sentence_vector)


@pytest.fixture(scope="module")
def emb():
    sentences = make_corpus(6_000)
    words, index, _ = build_vocabulary(sentences)
    pairs = skipgram_pairs(sentences, index)
    return Embeddings(svd_embeddings(ppmi(cooccurrence_matrix(pairs, len(words))), 24), words)


def test_analogy_accuracy(emb):
    good = [("man", "king", "woman", "queen"), ("man", "boy", "woman", "girl")]
    assert analogy_accuracy(emb, good) == 1.0
    assert analogy_accuracy(emb, good + [("man", "king", "woman", "soup")] * 2) == 0.5


def test_sentence_vectors_group_sentences_by_topic(emb):
    candidates = ["the dog chases the rabbit", "the king wears his crown", "we eat cheese and soup"]
    assert most_similar_sentence(emb, "a cat has fur and a tail", candidates) == candidates[0]
    assert most_similar_sentence(emb, "the queen sits on her throne", candidates) == candidates[1]
    assert most_similar_sentence(emb, "fresh bread for dinner", candidates) == candidates[2]
    assert sentence_vector(emb, "zzz qqq").tolist() == [0.0] * 24          # no known words


def test_averaging_ignores_word_order(emb):
    a = sentence_vector(emb, "the dog chases the cat")
    b = sentence_vector(emb, "the cat chases the dog")
    assert np.allclose(a, b)                                                 # opposite meanings, same vector


def test_concept_direction_separates_male_and_female_words(emb):
    gender = concept_direction(emb, [("man", "woman"), ("boy", "girl")])
    assert np.linalg.norm(gender) == pytest.approx(1.0)
    # Royal words were not used to define the direction, yet they separate along it.
    assert projection(emb, "queen", gender) > projection(emb, "king", gender)
    assert projection(emb, "princess", gender) > projection(emb, "prince", gender)
    assert abs(projection(emb, "bread", gender)) < abs(projection(emb, "queen", gender))


def test_removing_a_direction_erases_that_distinction_only(emb):
    gender = concept_direction(emb, [("man", "woman"), ("boy", "girl"), ("king", "queen")])
    cleaned = remove_direction(emb, gender)
    assert np.allclose(cleaned.unit @ gender, 0, atol=1e-9)
    assert cleaned.similarity("king", "queen") > emb.similarity("king", "queen")     # now closer together
    assert set(cleaned.most_similar("cat")) == {"dog", "horse", "rabbit"}            # other structure survives
