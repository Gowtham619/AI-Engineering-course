import pytest

from python_core import Timer, Vector, batched, chunk_words, group_by, word_counts

WORDS = "a b c d e f g".split()


def test_chunk_words_without_overlap():
    assert list(chunk_words(WORDS, 3)) == [["a", "b", "c"], ["d", "e", "f"], ["g"]]


def test_chunk_words_with_overlap():
    assert list(chunk_words(WORDS, 4, overlap=2)) == [
        ["a", "b", "c", "d"], ["c", "d", "e", "f"], ["e", "f", "g"]]


def test_chunk_words_does_not_emit_a_chunk_of_only_overlap():
    assert list(chunk_words("a b c d".split(), 4, overlap=2)) == [["a", "b", "c", "d"]]


def test_chunk_words_is_lazy():
    def endless():
        while True:
            yield "x"

    chunks = chunk_words(endless(), 2)
    assert next(chunks) == ["x", "x"]  # would hang if it consumed everything first


@pytest.mark.parametrize("size, overlap", [(0, 0), (3, 3), (3, -1)])
def test_chunk_words_rejects_bad_arguments(size, overlap):
    with pytest.raises(ValueError):
        list(chunk_words(WORDS, size, overlap))


def test_batched():
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]
    assert list(batched([], 2)) == []


def test_word_counts_and_group_by():
    assert word_counts("The cat the mat").most_common(1) == [("the", 2)]
    assert group_by(["apple", "avocado", "banana"], key=lambda w: w[0]) == {
        "a": ["apple", "avocado"], "b": ["banana"]}


def test_timer_measures_and_does_not_swallow_exceptions():
    ticks = iter([10.0, 12.5])
    with Timer(clock=lambda: next(ticks)) as t:
        pass
    assert t.elapsed == 2.5

    with pytest.raises(RuntimeError):
        with Timer():
            raise RuntimeError("boom")


def test_vector_behaves_like_a_builtin():
    v, w = Vector(1, 2, 3), Vector(4, 5, 6)
    assert len(v) == 3 and list(v) == [1.0, 2.0, 3.0] and v[0] == 1.0
    assert v + w == Vector(5, 7, 9)
    assert v * 2 == 2 * v == Vector(2, 4, 6)
    assert v @ w == 32
    assert abs(Vector(3, 4)) == 5
    assert repr(v) == "Vector(1, 2, 3)"
    assert len({v, Vector(1, 2, 3)}) == 1  # equal vectors hash equally


def test_vector_length_mismatch():
    with pytest.raises(ValueError):
        Vector(1, 2) + Vector(1, 2, 3)
