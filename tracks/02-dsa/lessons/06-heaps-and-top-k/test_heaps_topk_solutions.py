import random
import statistics

import pytest

from heaps_topk_solutions import RunningMedian, k_closest, kth_largest, most_common_words


def test_kth_largest():
    numbers = [3, 2, 1, 5, 6, 4]
    assert kth_largest(numbers, 2) == 5
    assert kth_largest(numbers, 6) == 1
    assert kth_largest([3, 3, 3], 2) == 3
    with pytest.raises(ValueError):
        kth_largest(numbers, 7)


def test_running_median_matches_the_statistics_module():
    rng = random.Random(3)
    stream = RunningMedian()
    seen = []
    for _ in range(200):
        number = rng.randint(-100, 100)
        seen.append(number)
        stream.add(number)
        assert stream.median() == statistics.median(seen)
    with pytest.raises(ValueError):
        RunningMedian().median()


def test_most_common_words():
    words = "b a b c a b d".split()
    assert most_common_words(words, 2) == ["b", "a"]
    assert most_common_words(words, 4) == ["b", "a", "c", "d"]   # c and d tie: alphabetical


def test_k_closest():
    points = [(3, 4), (1, 1), (-2, 0), (5, 5), (0, 1)]
    assert k_closest(points, 3) == [(0, 1), (1, 1), (-2, 0)]
    assert k_closest(points, 0) == []
