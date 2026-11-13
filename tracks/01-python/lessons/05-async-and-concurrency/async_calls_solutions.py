"""Solutions to the coding exercises for lesson 1.5."""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


async def retry_async(fn: Callable[[], Awaitable[R]], attempts: int = 3,
                      base_delay: float = 1.0,
                      sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> R:
    """Exercise 1: retry an async call with exponential backoff."""
    for attempt in range(attempts):
        try:
            return await fn()
        except Exception:
            if attempt == attempts - 1:
                raise
            await sleep(base_delay * 2 ** attempt)
    raise ValueError("attempts must be at least 1")


class RateLimiter:
    """Exercise 2: space calls at least 1/rate seconds apart.

        limiter = RateLimiter(rate=5)   # five calls per second
        async with limiter:
            await call()
    """

    def __init__(self, rate: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self._interval = 1 / rate
        self._clock = clock
        self._sleep = sleep
        self._next_slot = 0.0
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> None:
        async with self._lock:  # one caller at a time claims the next slot
            now = self._clock()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self._interval
        if wait > 0:
            await self._sleep(wait)

    async def __aexit__(self, *exc_info: object) -> None:
        return None


async def as_completed_with_index(fn: Callable[[T], Awaitable[R]], items: Iterable[T],
                                  limit: int = 5) -> AsyncIterator[tuple[int, R]]:
    """Exercise 3: yield (index, result) as each call finishes, for progress reporting."""
    semaphore = asyncio.Semaphore(limit)

    async def run(index: int, item: T) -> tuple[int, R]:
        async with semaphore:
            return index, await fn(item)

    tasks = [asyncio.create_task(run(i, item)) for i, item in enumerate(items)]
    for finished in asyncio.as_completed(tasks):
        yield await finished
