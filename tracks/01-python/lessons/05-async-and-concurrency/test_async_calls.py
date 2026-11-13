import asyncio
import threading

import pytest

from async_calls import (fake_llm_call, map_concurrent, map_concurrent_safe, map_threads,
                         with_timeout)


class Tracker:
    """Counts how many calls are in flight at once, without relying on wall-clock time."""

    def __init__(self):
        self.running = 0
        self.peak = 0

    async def call(self, item):
        self.running += 1
        self.peak = max(self.peak, self.running)
        await asyncio.sleep(0.001)
        self.running -= 1
        return item * 2


def test_map_concurrent_keeps_order_and_respects_limit():
    tracker = Tracker()
    results = asyncio.run(map_concurrent(tracker.call, range(20), limit=4))
    assert results == [n * 2 for n in range(20)]
    assert tracker.peak == 4


def test_limit_of_one_is_sequential():
    tracker = Tracker()
    asyncio.run(map_concurrent(tracker.call, range(5), limit=1))
    assert tracker.peak == 1


def test_order_is_kept_even_when_later_items_finish_first():
    async def slow_first(n):
        await asyncio.sleep(0.01 if n == 0 else 0)
        return n

    assert asyncio.run(map_concurrent(slow_first, range(3))) == [0, 1, 2]


async def fail_on_three(n):
    if n == 3:
        raise ValueError("three")
    return n


def test_map_concurrent_propagates_errors():
    with pytest.raises(ValueError):
        asyncio.run(map_concurrent(fail_on_three, range(5)))


def test_safe_variant_keeps_other_results():
    results = asyncio.run(map_concurrent_safe(fail_on_three, range(5)))
    assert results[:3] == [0, 1, 2] and results[4] == 4
    assert isinstance(results[3], ValueError)


def test_with_timeout():
    async def scenario():
        fast = await with_timeout(fake_llm_call("a", delay=0), seconds=1, default="timed out")
        slow = await with_timeout(fake_llm_call("b", delay=1), seconds=0.01, default="timed out")
        return fast, slow

    assert asyncio.run(scenario()) == ("reply to 'a'", "timed out")


def test_map_threads_runs_blocking_functions_in_other_threads():
    main = threading.get_ident()
    idents = map_threads(lambda _: threading.get_ident(), range(8), workers=4)
    assert len(idents) == 8 and main not in idents
    assert map_threads(str.upper, ["a", "b"]) == ["A", "B"]
