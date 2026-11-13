# 1.2 Functions, closures and decorators

**Time:** about 2.5 hours. **Prerequisites:** 1.1.

**After this lesson you can:**

- Explain what a closure is and what it captures
- Write decorators with and without arguments, and keep the wrapped function's metadata
- Read framework code that uses `@tool`, `@app.get`, `@retry` or `@pytest.fixture` and know what it does
- Build a tool registry that describes functions to a model

## Why it matters

Every AI framework you will use is decorator-driven. An agent framework turns `@tool def search(query: str)` into a description the model can read. A web framework turns `@app.post("/chat")` into a route. Retry, caching, tracing and rate limiting are all decorators. If a decorator looks like magic, you cannot debug what it does to your function.

## Concept

### Functions are values

A function can be stored in a variable, put in a dictionary, passed as an argument and returned from another function.

```python
handlers = {"add": lambda a, b: a + b, "mul": lambda a, b: a * b}
handlers["add"](2, 3)   # 5
```

That dictionary is already the core of tool calling: the model names a function, you look it up and call it.

Know the argument forms: positional, keyword, defaults, `*args` (extra positionals as a tuple), `**kwargs` (extra keywords as a dict), and keyword-only parameters after a bare `*`. A wrapper that accepts `*args, **kwargs` and passes them on can wrap any function.

### Closures

An inner function can use variables from the function that created it, and keeps them alive after that function returns.

```python
def make_counter():
    count = 0
    def counter():
        nonlocal count
        count += 1
        return count
    return counter
```

Each call to `make_counter` creates a separate `count`. `nonlocal` is needed only to *rebind* the variable; reading it or mutating an object it refers to needs nothing.

Closures capture variables, not values. This catches everyone once:

```python
callbacks = [lambda: i for i in range(3)]
[f() for f in callbacks]    # [2, 2, 2], not [0, 1, 2]
```

All three share the one variable `i`, which ends at 2. Bind the value explicitly: `lambda i=i: i`.

### Decorators

`@decorator` above a function is exactly this:

```python
def work(): ...
work = decorator(work)
```

A decorator is a function that takes a function and returns a replacement, usually a wrapper that does something before or after calling the original:

```python
def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            wrapper.last_elapsed = time.perf_counter() - start
    return wrapper
```

`functools.wraps` copies the original's name and docstring onto the wrapper. Without it, every decorated function is called `wrapper` in tracebacks, and anything that reads the docstring, such as a tool registry, gets nothing.

### Decorators with arguments

`@retry(times=3)` is a call that *returns* a decorator. So there are three levels:

```python
def retry(times):              # 1. takes the settings
    def decorator(fn):         # 2. takes the function
        def wrapper(*a, **kw): # 3. replaces the function
            ...
        return wrapper
    return decorator
```

### Registering decorators

A decorator does not have to wrap anything. It can record the function somewhere and return it unchanged. This is how routes, test fixtures, plugins and agent tools are collected.

## Build it from scratch

[decorator_patterns.py](decorator_patterns.py) builds each pattern; [test_decorator_patterns.py](test_decorator_patterns.py) tests them.

The one to study is `ToolRegistry`, a small version of what agent frameworks do. The decorator stores the function:

```python
def tool(self, fn):
    self._tools[fn.__name__] = fn
    return fn
```

and `describe` uses introspection to turn each function into data a model can read:

```python
params = {p.name: p.annotation.__name__
          for p in inspect.signature(fn).parameters.values()}
doc = inspect.getdoc(fn) or ""
{"name": name, "description": doc.split("\n")[0], "parameters": params}
```

So this function:

```python
@registry.tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
```

is described as `{"name": "add", "description": "Add two integers.", "parameters": {"a": "int", "b": "int"}}`. The function's name, type hints and docstring have become its interface to the model. That is why Track 9 spends a whole lesson on naming and documenting tools: the model reads exactly this.

Note `retry` takes `sleep` as a parameter, the same testability habit as `Timer`'s clock in lesson 1.1.

## In production

- `functools.cache` and `functools.lru_cache(maxsize=...)` replace `memoize`. Never cache functions with side effects or unhashable arguments.
- The `tenacity` library is the standard retry decorator, with exponential backoff and jitter.
- Agent SDKs generate full JSON Schemas from signatures, usually through Pydantic (lesson 1.3), instead of the simple type names here.
- Stacked decorators apply bottom-up: in `@a` over `@b` over `def f`, `b` wraps `f` and `a` wraps the result.

## Pitfalls

- **Forgetting `functools.wraps`.** Symptom: tool descriptions are empty, or every function is named `wrapper`.
- **Forgetting to return the result** from the wrapper. The decorated function silently returns `None`.
- **Writing `@retry` when the decorator needs `@retry()`.** The function is passed as the first setting. The error appears far from the cause.
- **Late-binding closures in loops**, shown above.
- **Retrying everything.** Retrying a `ValueError` from bad input just fails three times, slowly. Retry only errors that can succeed on a second attempt.

## Exercises

See [exercises.md](exercises.md). Solutions: [decorator_patterns_solutions.py](decorator_patterns_solutions.py).

## Quiz

1. What does `@d` above `def f` expand to?
2. Why does a decorator with arguments need three nested functions?
3. What does `functools.wraps` do?
4. When do you need `nonlocal`?
5. A registering decorator returns the function unchanged. What was the point of it?

<details>
<summary>Answers</summary>

1. `f = d(f)`.
2. One to receive the settings, one to receive the function, one to replace it.
3. Copies the wrapped function's name, docstring and other metadata onto the wrapper.
4. When an inner function assigns to a variable of an enclosing function.
5. The side effect: recording the function in a registry so something else can find and call it.

</details>

## Interview questions

1. **What is a closure? Give a use.** A function plus the enclosing variables it references; used for callbacks, factories, and decorators that keep state such as caches and counters.
2. **Write a retry decorator with a configurable number of attempts.** Three levels, `functools.wraps`, re-raise on the last attempt, retry only chosen exception types; mention backoff and jitter.
3. **How does a framework turn a Python function into a tool a model can call?** A registering decorator plus introspection: name, docstring and signature become a schema; the model returns a name and arguments; the framework looks up and calls the function.
4. **What goes wrong with `[lambda: i for i in range(3)]`?** Late binding: all lambdas see the final `i`.
