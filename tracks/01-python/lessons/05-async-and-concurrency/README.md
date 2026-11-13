# 1.5 Async and concurrency

**Time:** about 3 hours. **Prerequisites:** 1.2, 1.4.

**After this lesson you can:**

- Say whether a workload is I/O-bound or CPU-bound and pick asyncio, threads or processes accordingly
- Write `async` functions and run many of them concurrently with `asyncio.gather`
- Limit concurrency with a semaphore, and add timeouts
- Handle one failure among many concurrent calls without losing the rest

## Why it matters

An LLM call takes seconds, and almost all of that time is waiting for a server. Evaluating 500 test cases one at a time at 3 seconds each takes 25 minutes; twenty at a time takes about 75 seconds. Embedding a corpus, running an eval set, calling several tools in one agent step, and serving more than one user all depend on doing many slow calls at once, while staying under the provider's rate limit.

## Concept

### Two kinds of slow

| | I/O-bound | CPU-bound |
|---|---|---|
| The program is | Waiting: network, disk, database | Computing: parsing, maths, tokenizing |
| Examples | Model API calls, web requests, vector DB queries | Chunking a huge corpus, image processing |
| Helped by | `asyncio`, or threads | Multiple processes, or NumPy/native code |

AI application code is overwhelmingly I/O-bound.

### The three tools

| Tool | How it works | Use for |
|---|---|---|
| `asyncio` | One thread; tasks voluntarily pause at `await` so others can run | Many network calls, when your libraries are async |
| Threads | The OS switches between threads | Blocking libraries that have no async version |
| Processes | Separate Python interpreters on separate cores | CPU-heavy pure-Python work |

In standard CPython, the global interpreter lock (GIL) lets only one thread run Python bytecode at a time. Threads still help I/O-bound work, because a thread waiting on the network releases the lock, but they do not speed up CPU-bound Python code. (An optional free-threaded build without the GIL exists from Python 3.13; it is not the default.)

### async and await

`async def` defines a coroutine function. Calling it does not run it; it returns a coroutine object that runs when awaited.

```python
async def fake_llm_call(prompt, delay=0.2):
    await asyncio.sleep(delay)      # pause here; let other tasks run
    return f"reply to {prompt!r}"

result = asyncio.run(fake_llm_call("hi"))   # start the event loop and run to completion
```

`await` means "this will take a while; run something else meanwhile". The **event loop** is the scheduler that switches between paused tasks. Everything runs in one thread, so only one piece of your code runs at any instant, and switches happen only at `await`.

Awaiting calls one after another is still sequential:

```python
for p in prompts:
    await fake_llm_call(p)                                   # 10 calls: 2.0 s

await asyncio.gather(*(fake_llm_call(p) for p in prompts))   # 10 calls: 0.2 s
```

`gather` starts them all, waits for all, and returns results in the order you passed them, whichever finished first.

### Limiting concurrency

Unlimited concurrency gets you rate-limited or exhausts connections. A semaphore is a counter of free slots: `async with semaphore` takes one, waiting if none is free, and gives it back on exit.

```python
semaphore = asyncio.Semaphore(5)

async def run(item):
    async with semaphore:
        return await fn(item)
```

### Failures and timeouts

By default, if one task in `gather` raises, the exception propagates and you lose the other results. With `return_exceptions=True`, exceptions are returned in their slots, so 499 good results survive one bad call. Choose deliberately.

Every network call needs a timeout. `asyncio.wait_for(awaitable, timeout=...)` cancels it and raises `TimeoutError` when time runs out.

## Build it from scratch

[async_calls.py](async_calls.py) is a small toolkit; run it to see the numbers:

```bash
uv run python tracks/01-python/lessons/05-async-and-concurrency/async_calls.py
```

```
one at a time:     2.0s
all at once:       0.2s
two at a time:     1.0s
```

Ten calls of 0.2 seconds each: sequentially they add up, concurrently they overlap, and with a limit of two they run in five waves.

The core is `map_concurrent`, eight lines you will reuse in every eval and ingestion script:

```python
async def map_concurrent(fn, items, limit=5):
    semaphore = asyncio.Semaphore(limit)

    async def run(item):
        async with semaphore:
            return await fn(item)

    return await asyncio.gather(*(run(item) for item in items))
```

Look at how [test_async_calls.py](test_async_calls.py) tests the limit. It does not measure time, which would be slow and flaky. It counts how many calls are in flight at once and asserts the peak equals the limit.

`map_threads` covers the other common case: a blocking function you cannot make async. Inside async code, `await asyncio.to_thread(fn, arg)` does the same for a single call.

## In production

- Model SDKs ship async clients (for example `AsyncAnthropic`). Use them with `asyncio`; do not wrap the sync client in threads.
- `httpx` and `aiohttp` are the async HTTP clients. `requests` is blocking.
- Python 3.11 added `asyncio.TaskGroup` and `asyncio.timeout()`, which cancel sibling tasks cleanly when one fails. Prefer them in new application code when you want all-or-nothing behaviour.
- For large offline jobs that are not urgent, provider batch APIs are cheaper than running thousands of concurrent calls yourself (lesson 12.8).
- Rate limits are usually per minute, for both requests and tokens. A concurrency limit alone does not guarantee you stay under them; exercise 2 builds a rate limiter.

## Pitfalls

- **Calling a blocking function inside async code.** `time.sleep(1)` or `requests.get(...)` in a coroutine freezes every task, because nothing else can run until it returns. Symptom: concurrency gives no speed-up. Use the async equivalent or `asyncio.to_thread`.
- **Forgetting `await`.** You get a coroutine object instead of a result, and a "coroutine was never awaited" warning.
- **Unbounded `gather` over thousands of items.** You hit rate limits and get a storm of errors. Always bound it.
- **Expecting threads to speed up CPU work.** They will not, because of the GIL.
- **Shared mutable state across threads.** With threads, two can modify the same object at once; protect it with a lock or avoid sharing. Asyncio tasks only switch at `await`, which makes this much rarer there.
- **Timing-based tests.** They fail at random on a busy machine. Count or inject a clock instead.

## Exercises

See [exercises.md](exercises.md). Solutions: [async_calls_solutions.py](async_calls_solutions.py).

## Quiz

1. Is calling a model API I/O-bound or CPU-bound, and which tool fits?
2. What does calling an `async def` function return?
3. Why is a loop of `await` calls not concurrent?
4. What does `asyncio.Semaphore(5)` guarantee?
5. What does `return_exceptions=True` change in `gather`?
6. Why does `time.sleep` inside a coroutine cause trouble?

<details>
<summary>Answers</summary>

1. I/O-bound; `asyncio` (or threads if the library is blocking).
2. A coroutine object; the body has not started.
3. Each `await` waits for that call to finish before the next one starts.
4. At most five tasks are inside the guarded block at once.
5. Exceptions are returned as results in their positions instead of being raised, so other results are kept.
6. It blocks the single thread the event loop runs on, so no other task can make progress.

</details>

## Interview questions

1. **Explain the GIL and its practical effect.** One thread runs Python bytecode at a time; threads help I/O-bound work but not CPU-bound; use processes or native code for CPU work; mention the optional free-threaded build.
2. **asyncio or threads for calling an LLM API 10,000 times?** Asyncio with the provider's async client, bounded concurrency, retries with backoff and a rate limiter; or the batch API if latency does not matter.
3. **How do you avoid overwhelming a rate-limited API?** A semaphore for concurrent requests, a rate limiter for requests and tokens per minute, exponential backoff with jitter on 429s, and honouring `retry-after`.
4. **One of 500 concurrent calls fails. What should happen?** It depends: for an eval run, keep the other results, record the failure and retry it; for an all-or-nothing transaction, cancel the rest. Name `return_exceptions` and `TaskGroup`.
5. **How would you test concurrent code?** Deterministically: inject clocks and sleeps, count in-flight calls, avoid wall-clock assertions.
