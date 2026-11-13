import os

import pytest

from python_core_solutions import dedupe, sliding_window, temp_env, top_k_words


def test_sliding_window():
    assert list(sliding_window("abcd", 2)) == [("a", "b"), ("b", "c"), ("c", "d")]
    assert list(sliding_window("ab", 3)) == []


def test_top_k_words():
    text = "the cat and the dog and the bird"
    assert top_k_words(text, 2) == [("the", 3), ("and", 2)]
    assert top_k_words(text, 1, stop_words=frozenset({"the", "and"}))[0][1] == 1


def test_temp_env_restores_previous_state(monkeypatch):
    monkeypatch.delenv("COURSE_TEST_VAR", raising=False)
    with temp_env("COURSE_TEST_VAR", "1"):
        assert os.environ["COURSE_TEST_VAR"] == "1"
    assert "COURSE_TEST_VAR" not in os.environ

    monkeypatch.setenv("COURSE_TEST_VAR", "old")
    with pytest.raises(RuntimeError):
        with temp_env("COURSE_TEST_VAR", "new"):
            raise RuntimeError
    assert os.environ["COURSE_TEST_VAR"] == "old"


def test_dedupe_keeps_order():
    assert dedupe([3, 1, 3, 2, 1]) == [3, 1, 2]
