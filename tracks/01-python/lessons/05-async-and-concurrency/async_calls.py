"""Lesson 1.5: running many slow calls at once, safely.

    uv run python tracks/01-python/lessons/05-async-and-concurrency/async_calls.py
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


async def fake_llm_call(prompt: str, delay: float = 0.2) -> str:
    """Stands in for a network call: it waits, without using the CPU."""
    await asyncio.sleep(delay)
    return f"reply to {prompt!r}"


async def map_concurrent(fn: Callable[[T], Awaitable[R]], items: Iterable[T],
                         limit: int = 5) -> list[R]:
    """Run fn on every item, at most `limit` at a time. Results keep the input order.

    If any call raises, the exception propagates to the caller.
    """
    semaphore = asyncio.Semaphore(limit)

    async def run(item: T) -> R:
        async with semaphore:  # waits here while `limit` calls are already running
            return await fn(item)

    return await asyncio.gather(*(run(item) for item in items))


async def map_concurrent_safe(fn: Callable[[T], Awaitable[R]], items: Iterable[T],
                              limit: int = 5) -> list[R | Exception]:
    """Like map_concurrent, but one failure does not lose the other results:
    a failed item's slot holds its exception."""
    semaphore = asyncio.Semaphore(limit)

    async def run(item: T) -> R:
        async with semaphore:
            return await fn(item)

    return await asyncio.gather(*(run(item) for item in items), return_exceptions=True)


async def with_timeout(awaitable: Awaitable[R], seconds: float, default: R) -> R:
    """Return `default` if the awaitable takes longer than `seconds`."""
    try:
        return await asyncio.wait_for(awaitable, timeout=seconds)
    except asyncio.TimeoutError:
        return default


def map_threads(fn: Callable[[T], R], items: Iterable[T], workers: int = 5) -> list[R]:
    """The same idea for blocking functions you cannot make async (an old SDK,
    file or database calls): run them in a pool of threads."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


async def demo() -> None:
    prompts = [f"question {i}" for i in range(10)]

    start = time.perf_counter()
    for prompt in prompts:
        await fake_llm_call(prompt)
    print(f"one at a time:     {time.perf_counter() - start:.1f}s")

    start = time.perf_counter()
    await map_concurrent(fake_llm_call, prompts, limit=10)
    print(f"all at once:       {time.perf_counter() - start:.1f}s")

    start = time.perf_counter()
    await map_concurrent(fake_llm_call, prompts, limit=2)
    print(f"two at a time:     {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    asyncio.run(demo())
