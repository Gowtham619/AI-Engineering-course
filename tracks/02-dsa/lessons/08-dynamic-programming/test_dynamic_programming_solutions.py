import pytest

from dynamic_programming_solutions import (can_segment, longest_increasing_subsequence,
                                           max_subarray, rouge_l, word_error_rate)


def test_max_subarray():
    assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6   # 4 - 1 + 2 + 1
    assert max_subarray([-3, -1, -2]) == -1
    assert max_subarray([5]) == 5


def test_word_error_rate():
    assert word_error_rate("the cat sat on the mat", "the cat sat on the mat") == 0
    assert word_error_rate("the cat sat on the mat", "the cat sit on mat") == pytest.approx(2 / 6)
    assert word_error_rate("hello", "") == 1.0
    with pytest.raises(ValueError):
        word_error_rate("", "anything")


def test_rouge_l():
    assert rouge_l("the cat sat on the mat", "the cat sat on the mat") == 1.0
    assert rouge_l("the cat sat", "dogs bark loudly") == 0.0
    # LCS is "the cat on mat" (4 words): precision 4/6, recall 4/6.
    assert rouge_l("the cat sat on the mat", "the cat lay on a mat") == pytest.approx(4 / 6)


def test_can_segment():
    vocabulary = {"un", "believ", "able", "believable", "the", "re"}
    assert can_segment("unbelievable", vocabulary) in (["un", "believ", "able"], ["un", "believable"])
    assert "".join(can_segment("thereun", vocabulary)) == "thereun"
    assert can_segment("unknown", vocabulary) is None
    assert can_segment("", vocabulary) == []


def test_longest_increasing_subsequence():
    assert longest_increasing_subsequence([10, 9, 2, 5, 3, 7, 101, 18]) == 4   # 2 3 7 18
    assert longest_increasing_subsequence([5, 5, 5]) == 1
    assert longest_increasing_subsequence([]) == 0
