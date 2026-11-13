import pytest

from hashing import (HashMap, LRUCache, count_subarrays_with_sum, dedupe_documents,
                     group_anagrams, two_sum)


def test_hash_map_put_get_overwrite_remove():
    table = HashMap()
    table.put("a", 1)
    table.put("b", 2)
    table.put("a", 10)
    assert table.get("a") == 10 and table.get("b") == 2
    assert table.get("missing") is None and table.get("missing", 0) == 0
    assert len(table) == 2 and "a" in table and "z" not in table
    assert table.remove("a") is True and table.remove("a") is False
    assert len(table) == 1 and "a" not in table


def test_hash_map_grows_and_keeps_buckets_short():
    table = HashMap(capacity=4)
    for i in range(10_000):
        table.put(f"key-{i}", i)
    assert len(table) == 10_000
    assert all(table.get(f"key-{i}") == i for i in range(0, 10_000, 97))
    assert sorted(table) == sorted(f"key-{i}" for i in range(10_000))
    assert table.longest_bucket <= 8  # without resizing, a bucket would hold about 2,500


def test_hash_map_handles_colliding_keys():
    class SameHash:
        def __init__(self, name):
            self.name = name

        def __hash__(self):
            return 42  # every instance lands in the same bucket

        def __eq__(self, other):
            return self.name == other.name

    table = HashMap()
    a, b = SameHash("a"), SameHash("b")
    table.put(a, 1)
    table.put(b, 2)
    assert table.get(a) == 1 and table.get(b) == 2  # equality separates them


def test_two_sum():
    assert two_sum([8, 3, 11, 4, 6], 10) == (3, 4)
    assert two_sum([5, 5], 10) == (0, 1)
    assert two_sum([1, 2], 10) is None


def test_group_anagrams():
    groups = group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"])
    assert sorted(sorted(g) for g in groups) == [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]]


@pytest.mark.parametrize("numbers, target, expected", [
    ([1, 1, 1], 2, 2),
    ([1, 2, 3], 3, 2),          # [1, 2] and [3]
    ([3, 4, -7, 1, 3], 0, 1),   # [3, 4, -7]
    ([1, -1, 1, -1], 0, 4),     # negatives: a sliding window cannot do this
    ([], 0, 0),
])
def test_count_subarrays_with_sum(numbers, target, expected):
    brute_force = sum(1 for i in range(len(numbers)) for j in range(i + 1, len(numbers) + 1)
                      if sum(numbers[i:j]) == target)
    assert count_subarrays_with_sum(numbers, target) == expected == brute_force


def test_dedupe_documents_ignores_case_and_spacing():
    documents = ["Reset your password.", "reset  your   PASSWORD.", "Contact support."]
    assert dedupe_documents(documents) == ["Reset your password.", "Contact support."]


def test_lru_cache_evicts_least_recently_used():
    cache = LRUCache(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1      # "a" is now the most recent
    cache.put("c", 3)               # evicts "b"
    assert cache.get("b") is None and cache.get("a") == 1 and cache.get("c") == 3
    assert len(cache) == 2 and (cache.hits, cache.misses) == (3, 1)
    with pytest.raises(ValueError):
        LRUCache(0)
