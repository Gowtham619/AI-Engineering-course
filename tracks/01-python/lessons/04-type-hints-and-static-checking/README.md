# 1.4 Type hints and static checking

**Time:** about 2.5 hours. **Prerequisites:** 1.3.

**After this lesson you can:**

- Annotate functions, including optional values, callables and containers
- Write generic functions and classes with `TypeVar`
- Use `Literal` and `TypedDict` to type the dictionaries that model APIs exchange
- Run a type checker and read its errors

## Why it matters

Type hints are how modern Python code documents itself, and how tools find bugs before the code runs. In AI code they do a third job: frameworks read your annotations at runtime to build schemas. Pydantic models, tool definitions and FastAPI endpoints are all generated from type hints, so a wrong or missing annotation becomes a wrong instruction to a model.

## Concept

### Hints are not enforced

Python ignores annotations at runtime. `def f(x: int)` accepts a string. Hints matter because a **type checker** (mypy or pyright) reads them and reports contradictions without running the code, and because libraries such as Pydantic choose to read them.

### The vocabulary

```python
def embed(texts: list[str], batch_size: int = 32) -> list[list[float]]: ...
```

| You want to say | Write |
|---|---|
| A list of strings; a dict from str to int | `list[str]`, `dict[str, int]` |
| A string or nothing | `str \| None` |
| One of several types | `int \| str` |
| Any read-only sequence (list, tuple, str) | `Sequence[T]` from `collections.abc` |
| Anything you can loop over once | `Iterable[T]` |
| A function from str to int | `Callable[[str], int]` |
| Exactly these string values | `Literal["user", "assistant"]` |
| A dict with fixed keys | a `TypedDict` |
| Anything at all (opting out) | `Any` |

Accept the most general type you can (`Iterable`, `Sequence`) and return a specific one (`list`). That makes functions easy to call and their results easy to use.

### `None` and narrowing

`str | None` means callers may pass `None` and you must handle it. The checker tracks your checks:

```python
def shout(text: str | None) -> str:
    if text is None:
        return ""
    return text.upper()     # here the checker knows text is str
```

This is called narrowing. `isinstance` checks narrow the same way. Forgetting to handle `None` is the most common bug type checkers catch.

### Literal and TypedDict

Model APIs exchange dictionaries with fixed keys and a few allowed string values. Plain `dict[str, str]` says nothing about that. These do:

```python
Role = Literal["user", "assistant"]

class Message(TypedDict):
    role: Role
    content: str
```

At runtime a `Message` is an ordinary dict. To the checker, `{"role": "system", "content": "hi"}` is an error, and so is a missing `content` key.

### Generics

A `TypeVar` stands for "some type, the same one each time it appears":

```python
T = TypeVar("T")

def first(items: Sequence[T], default: T | None = None) -> T | None: ...
```

Given a `list[int]` the checker knows the result is `int | None`; given `list[str]`, `str | None`. Without the type variable you would have to return `Any` and lose all checking downstream. Classes can be generic too: `Stack[int]` and `Stack[str]` share one implementation.

## Build it from scratch

[type_hints.py](type_hints.py) uses every construct above and passes `mypy --strict`. The more instructive file is [type_errors_demo.py](type_errors_demo.py): five functions, each with a bug that Python would not report until the bad line ran, or would never report at all. Run the checker on it:

```bash
uv run mypy --strict tracks/01-python/lessons/04-type-hints-and-static-checking/type_errors_demo.py
```

It reports all five without executing anything:

| Bug | What the checker says |
|---|---|
| `{"role": "system", ...}` returned as a `Message` | `"system"` is not `Literal['user', 'assistant']` |
| `{"role": "user"}` returned as a `Message` | Missing key `"content"` |
| `first(names).upper()` | `None` has no attribute `upper` |
| `shout(42)` | Argument has type `int`; expected `str \| None` |
| `stack.push("three")` on a `Stack[int]` | Argument has type `str`; expected `int` |

[test_type_hints.py](test_type_hints.py) runs mypy from a test and asserts exactly that.

`Ok` and `Err` show a pattern worth knowing: returning errors as values. `safe_divide` returns `Ok[float] | Err`, and the checker forces every caller to deal with both cases before it can touch `.value`. Agent code uses this shape for tool results, where a failed tool call is ordinary data to hand back to the model, not an exception.

One detail in `to_role`: comparing a `str` with `==` does not narrow it to a literal type, so the function returns the literal itself in each branch. Type checkers are conservative, and learning what they can and cannot infer is part of using them.

## In production

- **mypy and pyright** are the two main checkers. Pyright powers VS Code's Pylance and is faster; mypy is the older standard. Pick one and run it in CI.
- Start strict on new code. On an existing untyped codebase, enable checking module by module.
- Python 3.12 added a shorter generic syntax: `def first[T](items: Sequence[T]) -> T | None`. This course uses `TypeVar` because it supports Python 3.11.
- `from __future__ import annotations` stores annotations as strings. It allows forward references, but code that reads annotations at runtime must resolve them with `typing.get_type_hints`.
- Use `Protocol` (lesson 1.3) to type "anything with this method".

## Pitfalls

- **Believing hints validate input.** They do not run. Use Pydantic for untrusted data.
- **`Any` spreading.** One `Any` silently switches off checking for everything it touches. Search for it in reviews.
- **`# type: ignore` without a reason.** Always add the error code and a comment.
- **Annotating parameters as `list` when you only iterate.** It rejects tuples and generators for no reason. Use `Iterable` or `Sequence`.
- **Hints that lie.** A function annotated `-> str` that can return `None` is worse than no hint. Run the checker.

## Exercises

See [exercises.md](exercises.md). Solutions: [type_hints_solutions.py](type_hints_solutions.py).

## Quiz

1. What happens at runtime if you call `def f(x: int)` with a string?
2. What does `str | None` oblige the function body to do?
3. What is the difference between `dict[str, str]` and a `TypedDict`?
4. Why use a `TypeVar` in `first` instead of returning `Any`?
5. Why prefer `Iterable[str]` over `list[str]` for a parameter?

<details>
<summary>Answers</summary>

1. Nothing, until some operation on `x` fails. Annotations are not enforced.
2. Handle the `None` case before using it as a string.
3. A `TypedDict` fixes the keys and gives each its own value type.
4. So the checker knows the result has the same element type as the input and keeps checking code that uses it.
5. The function then accepts any iterable, including tuples and generators.

</details>

## Interview questions

1. **Does Python enforce type hints? Then why use them?** No; they enable static checking, editor support and documentation, and libraries use them to generate validation and schemas.
2. **What is the difference between static typing and runtime validation?** Static checking proves consistency of your own code before running; runtime validation checks actual data from outside. You need both: mypy or pyright plus Pydantic.
3. **Explain generics with an example.** A `TypeVar` links input and output types, for example a cache `Cache[K, V]` or `first(Sequence[T]) -> T | None`.
4. **How would you introduce type checking to a large untyped codebase?** Run the checker in CI in permissive mode, type the boundaries and most-used modules first, enable strictness per module, and do not allow new untyped code.
