import asyncio

import pytest

from async_calls_solutions import RateLimiter, as_completed_with_index, retry_async


def test_retry_async_backs_off_then_succeeds():
    delays, calls = [], []

    async def record(seconds):
        delays.append(seconds)

    async def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError
        return "ok"

    assert asyncio.run(retry_async(flaky, attempts=4, base_delay=1, sleep=record)) == "ok"
    assert delays == [1, 2]


def test_retry_async_raises_after_last_attempt():
    async def record(seconds):
        pass

    async def always_fails():
        raise ConnectionError

    with pytest.raises(ConnectionError):
        asyncio.run(retry_async(always_fails, attempts=2, sleep=record))


def test_rate_limiter_spaces_calls():
    now = [0.0]
    waits = []

    async def fake_sleep(seconds):
        waits.append(round(seconds, 3))

    async def scenario():
        limiter = RateLimiter(rate=4, clock=lambda: now[0], sleep=fake_sleep)
        for _ in range(3):  # three calls at the same instant
            async with limiter:
                pass
        now[0] = 10.0       # long idle period: no waiting needed
        async with limiter:
            pass

    asyncio.run(scenario())
    assert waits == [0.25, 0.5]


def test_as_completed_yields_fastest_first_with_original_index():
    async def work(delay):
        await asyncio.sleep(delay)
        return delay

    async def collect():
        return [pair async for pair in as_completed_with_index(work, [0.03, 0.0, 0.015])]

    assert asyncio.run(collect()) == [(1, 0.0), (2, 0.015), (0, 0.03)]
