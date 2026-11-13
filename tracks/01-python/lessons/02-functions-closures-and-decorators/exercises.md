# Exercises: 1.2 Functions, closures and decorators

Solutions are in [decorator_patterns_solutions.py](decorator_patterns_solutions.py).

## 1. Count calls

Write a decorator `count_calls` that exposes how many times the function has been called as an attribute, `fn.calls`. Keep the function's name intact.

## 2. Rate limit

Write `rate_limit(max_calls, period, clock=time.monotonic)`, a decorator that raises `RateLimitExceeded` if the function is called more than `max_calls` times within any `period` seconds. Take the clock as a parameter so the test controls time.

Hint: keep the timestamps of recent calls in a `deque` and drop the ones that have left the window.

This is the client-side counterpart of the rate limits every model API enforces.

## 3. Validate types

Write a decorator `validate_types` that checks each argument against the function's annotation at call time and raises a `TypeError` naming the parameter, the expected type and the actual type. Handle only annotations that are plain classes (`int`, `str`); skip anything else. Hint: `inspect.signature(fn).bind(*args, **kwargs)`.

Then consider: what would it take to handle `list[int]` or `int | None`? That question is why Pydantic exists (lesson 1.3).

## 4. Fix the bug

Without running it, say what this prints and why. Then fix it two ways.

```python
def make_multipliers():
    return [lambda x: x * n for n in (1, 2, 3)]

print([m(10) for m in make_multipliers()])
```

<details>
<summary>Answer</summary>

It prints `[30, 30, 30]`. The lambdas capture the variable `n`, which is 3 by the time any of them runs. Fix with a default argument, `lambda x, n=n: x * n`, or with `functools.partial(operator.mul, n)`.

</details>

## 5. Stretch: add a decorator to the registry

Extend `ToolRegistry.tool` so it can also be used with an argument, `@registry.tool(name="search_docs")`, while `@registry.tool` without parentheses keeps working. Hint: check whether the first argument is callable.
