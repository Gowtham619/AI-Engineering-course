from collections import Counter

from aicourse.corpus import generate_corpus, make_vocabulary


def test_vocabulary_is_distinct_and_reproducible():
    words = make_vocabulary(500)
    assert len(set(words)) == 500
    assert words == make_vocabulary(500)
    assert all(word.isalpha() and word.islower() for word in words)


def test_corpus_is_reproducible_and_sized():
    docs = generate_corpus(200, seed=4)
    assert docs == generate_corpus(200, seed=4)
    assert docs != generate_corpus(200, seed=5)
    assert len(docs) == 200
    assert all(6 <= len(doc.split()) <= 16 for doc in docs)


def test_word_frequencies_follow_zipfs_law():
    counts = Counter(word for doc in generate_corpus(5_000) for word in doc.split())
    ranked = [count for _, count in counts.most_common()]
    # The most common word is used roughly twice as often as the second and
    # about ten times as often as the tenth.
    assert 1.6 < ranked[0] / ranked[1] < 2.5
    assert 7 < ranked[0] / ranked[9] < 14
    assert ranked[0] > 100 * ranked[1000]
