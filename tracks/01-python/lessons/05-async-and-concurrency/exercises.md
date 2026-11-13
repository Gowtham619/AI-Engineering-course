# Exercises: 1.5 Async and concurrency

Solutions are in [async_calls_solutions.py](async_calls_solutions.py). Test with `asyncio.run(...)` and never with real waiting: inject the sleep function.

## 1. Async retry

Write `retry_async(fn, attempts=3, base_delay=1.0, sleep=asyncio.sleep)` where `fn` is a zero-argument async function. Retry on any exception with delays of `base_delay`, twice that, four times that, and re-raise after the last attempt.

## 2. A rate limiter

Write an async context manager `RateLimiter(rate)` that spaces entries at least `1 / rate` seconds apart, so `rate=5` allows five calls per second. Take `clock` and `sleep` as parameters. Three callers arriving at the same instant with `rate=4` should wait 0, 0.25 and 0.5 seconds.

Hint: store the time of the next free slot. Each caller reads it, advances it by one interval, and sleeps until its own slot.

Combine it with `map_concurrent`: why do you need both a concurrency limit and a rate limit?

<details>
<summary>Answer</summary>

They bound different things. A concurrency limit caps calls in flight; with fast calls, five in flight can still be hundreds per minute. A rate limit caps calls started per unit of time; with slow calls, it can still let in-flight calls pile up. Providers enforce rates, and your own resources care about concurrency.

</details>

## 3. Progress as results arrive

`map_concurrent` returns nothing until everything is done. Write an async generator `as_completed_with_index(fn, items, limit)` that yields `(index, result)` as each call finishes, fastest first, so a caller can show progress. Hint: `asyncio.create_task` and `asyncio.as_completed`.

## 4. Find the blocking call

This is meant to run ten calls concurrently but takes ten seconds. Explain why and fix it two ways.

```python
import asyncio, time

async def call(i):
    time.sleep(1)
    return i

async def main():
    return await asyncio.gather(*(call(i) for i in range(10)))
```

<details>
<summary>Answer</summary>

`time.sleep` blocks the event loop's only thread, so the coroutines run one after another. Fix 1: `await asyncio.sleep(1)`, the async equivalent. Fix 2, for a blocking function you cannot change: `await asyncio.to_thread(time.sleep, 1)`.

</details>

## 5. Stretch: concurrent calls to the course client

`aicourse.llm`'s `complete` is a blocking method. Write `complete_many(llm, prompts, limit)` that runs it for many prompts concurrently using `asyncio.to_thread` and a semaphore, returning replies in order. Test it with `MockLLM`. Then say what you would change if the client had an async `acomplete` method.
