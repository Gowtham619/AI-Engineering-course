# Exercises: 1.4 Type hints and static checking

Solutions are in [type_hints_solutions.py](type_hints_solutions.py). Check your answers with `uv run mypy --strict your_file.py`.

## 1. Annotate untyped code

Add full annotations to these three functions so they pass `mypy --strict`. Use type variables so no information is lost, and accept the most general input type that works.

```python
def chunk(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]

def index_by(items, key):
    return {key(item): item for item in items}

def find(items, predicate):
    for item in items:
        if predicate(item):
            return item
    return None
```

Hint for `index_by`: dictionary keys must be hashable. A `TypeVar` can be restricted with `bound=Hashable`.

## 2. Type a tool call

Define a `TypedDict` named `ToolCall` with a `name` and an `arguments` dictionary, and a `Literal` type `StopReason` covering `end_turn`, `max_tokens`, `tool_use` and `refusal`. Write `should_continue(stop_reason: StopReason) -> bool` that is true only for `tool_use`. Then call it with `"stop"` and read the checker's error.

## 3. A generic cache

Write `Cache[K, V]`, constructed with a `load` function from `K` to `V`. `cache.get(key)` returns the cached value or calls `load` once and stores the result. Track the number of misses. With `Cache[str, int](load=len)`, confirm the checker rejects `cache.get(3)`.

## 4. A protocol with hints

Define an `Embedder` protocol with `embed(text: str) -> list[float]` and a function `embed_all(embedder, texts)`. Write a fake embedder in a test and pass it in.

## 5. Find the bugs first

Before running the checker on `type_errors_demo.py`, read it and predict the line and the reason for each error. Then run it and compare. Which one would have shown up soonest in testing, and which could have reached production?

<details>
<summary>Answer</summary>

`shout(42)` and `first(names).upper()` on an empty list fail as soon as the line runs, if a test covers that case. The two `Message` bugs and the mixed stack do not fail in Python at all: the bad dictionary is simply sent to the API, which rejects it at runtime, possibly only in production.

</details>
