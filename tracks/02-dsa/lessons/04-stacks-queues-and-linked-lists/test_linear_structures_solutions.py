import json

import pytest

from linear_structures_solutions import (LinkedLRUCache, QueueFromStacks, close_truncated_json,
                                         days_until_warmer)


@pytest.mark.parametrize("truncated, expected", [
    ('{"name": "Ada", "tags": ["x", "y"', {"name": "Ada", "tags": ["x", "y"]}),
    ('{"a": {"b": [1, 2', {"a": {"b": [1, 2]}}),
    ('{"note": "use } and ] freely', {"note": "use } and ] freely"}),
    ('{"quote": "she said \\"hi\\"', {"quote": 'she said "hi"'}),
    ('{"done": true}', {"done": True}),
])
def test_close_truncated_json(truncated, expected):
    assert json.loads(close_truncated_json(truncated)) == expected


def test_close_truncated_json_rejects_mismatched_input():
    with pytest.raises(ValueError):
        close_truncated_json('{"a": [1, 2}')


def test_days_until_warmer():
    assert days_until_warmer([73, 74, 75, 71, 69, 72, 76, 73]) == [1, 1, 4, 2, 1, 1, 0, 0]
    assert days_until_warmer([]) == []


def test_queue_from_stacks_is_first_in_first_out():
    queue = QueueFromStacks()
    queue.push(1), queue.push(2)
    assert queue.pop() == 1
    queue.push(3)
    assert [queue.pop(), queue.pop()] == [2, 3] and len(queue) == 0
    with pytest.raises(IndexError):
        queue.pop()


def test_linked_lru_cache():
    cache = LinkedLRUCache(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)                      # evicts "b"
    assert cache.get("b") is None
    assert cache.keys_by_recency() == ["c", "a"]
    cache.put("a", 10)                     # update moves it to the front
    assert cache.keys_by_recency() == ["a", "c"] and cache.get("a") == 10
