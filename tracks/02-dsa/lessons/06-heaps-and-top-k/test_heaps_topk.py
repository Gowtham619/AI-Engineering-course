import random

import pytest

from heaps_topk import MinHeap, TaskQueue, merge_ranked, top_k


def test_min_heap_pops_in_sorted_order():
    rng = random.Random(0)
    values = [rng.randint(0, 1000) for _ in range(500)]
    heap = MinHeap(values)
    assert len(heap) == 500 and heap.peek() == min(values)
    assert [heap.pop() for _ in range(500)] == sorted(values)
    with pytest.raises(IndexError):
        heap.pop()


def test_min_heap_keeps_the_parent_rule_after_every_operation():
    heap = MinHeap()
    rng = random.Random(1)
    for step in range(300):
        if heap and rng.random() < 0.4:
            heap.pop()
        else:
            heap.push(rng.randint(0, 50))
        items = heap._items
        assert all(items[(i - 1) // 2] <= items[i] for i in range(1, len(items)))


def test_top_k_returns_best_first():
    scores = [(0.2, "a"), (0.9, "b"), (0.5, "c"), (0.7, "d"), (0.1, "e")]
    assert top_k(scores, 3) == [(0.9, "b"), (0.7, "d"), (0.5, "c")]
    assert top_k(scores, 10) == sorted(scores, reverse=True)
    assert top_k(scores, 0) == [] and top_k([], 3) == []


def test_top_k_works_on_a_stream_and_matches_sorting():
    rng = random.Random(2)
    scores = [(rng.random(), f"doc{i}") for i in range(5_000)]
    assert top_k(iter(scores), 10) == sorted(scores, reverse=True)[:10]


def test_merge_ranked():
    shard_a = [(0.9, "a1"), (0.4, "a2"), (0.1, "a3")]
    shard_b = [(0.8, "b1"), (0.7, "b2")]
    shard_c: list = []
    assert merge_ranked([shard_a, shard_b, shard_c], 3) == [(0.9, "a1"), (0.8, "b1"), (0.7, "b2")]
    assert len(merge_ranked([shard_a, shard_b], 10)) == 5
    assert merge_ranked([], 3) == []


def test_merge_ranked_only_reads_what_it_needs():
    class Counting(list):
        reads = 0

        def __getitem__(self, index):
            Counting.reads += 1
            return super().__getitem__(index)

    shards = [Counting((1 - i / 10_000, f"s{s}-{i}") for i in range(10_000)) for s in range(4)]
    merge_ranked(shards, 5)
    assert Counting.reads < 40  # out of 40,000 items


def test_task_queue_orders_by_priority_then_arrival():
    queue = TaskQueue()
    queue.add("write report", priority=2)
    queue.add("fix outage", priority=0)
    queue.add("answer email", priority=2)
    queue.add("review PR", priority=1)
    assert [queue.next() for _ in range(len(queue))] == [
        "fix outage", "review PR", "write report", "answer email"]
