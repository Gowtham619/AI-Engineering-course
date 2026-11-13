# 1.1 Python core in one sitting

**Time:** about 3 hours. **Prerequisites:** Track 0; programming experience in any language.

**After this lesson you can:**

- Pick the right built-in collection for a job
- Write generators and explain why data pipelines use them
- Write a context manager two ways
- Make your own classes work with `len()`, `for`, `==`, `+` and `repr()`

## Why it matters

This is a refresher, not an introduction: it covers the features that separate "can write Python" from "writes Python the way AI codebases do". Document pipelines are generators. Model clients, files and database connections are context managers. PyTorch tensors and NumPy arrays feel natural only because they implement the data model you will implement here.

## Concept

### Collections: choose by operation

| Type | Use it when | Cost to know |
|---|---|---|
| `list` | Ordered, index by position, append at the end | `x in list` scans everything: O(n) |
| `tuple` | Fixed-size record; needs to be hashable | Immutable |
| `dict` | Look up by key; insertion-ordered | Lookup is O(1) on average |
| `set` | Membership tests, deduplication | `x in set` is O(1) |
| `collections.Counter` | Counting things | `most_common(k)` gives top-k |
| `collections.defaultdict` | Grouping without "is the key there yet?" checks | |
| `collections.deque` | Queue; fixed-size sliding window with `maxlen` | Fast at both ends |

The most common performance bug in beginner Python is a membership test against a list inside a loop. If you test membership more than once, use a set.

### Comprehensions

```python
lengths = [len(w) for w in words if w.isalpha()]      # list
index   = {w: i for i, w in enumerate(vocab)}        # dict
unique  = {w.lower() for w in words}                 # set
total   = sum(len(w) for w in words)                 # generator: no list is built
```

Use them for a single transform or filter. If you need two nested loops plus a condition, write a normal loop.

### Generators

A function containing `yield` returns a generator: it produces values one at a time, on demand, and remembers where it was between values.

```python
def read_words(path):
    with open(path) as f:
        for line in f:
            yield from line.split()
```

Nothing runs until something iterates. That makes generators composable into pipelines that process data far larger than memory:

```python
chunks = chunk_words(read_words("corpus.txt"), size=200, overlap=20)
for batch in batched(chunks, 32):
    embed(batch)          # only 32 chunks exist at any moment
```

Two things to remember: a generator can be consumed only once, and errors inside it surface when you iterate, not when you create it.

### Context managers

`with` guarantees cleanup, even when the block raises. You can write one as a class with `__enter__` and `__exit__`, or as a generator with `@contextmanager`:

```python
from contextlib import contextmanager

@contextmanager
def temp_env(name, value):
    old = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        ...restore old...
```

Everything before `yield` is setup; the `finally` block is cleanup.

### The data model

Python's syntax is sugar for method calls. `len(x)` calls `x.__len__()`, `a + b` calls `a.__add__(b)`, `for item in x` calls `x.__iter__()`. Implement these "dunder" methods and your objects work with the language's own syntax.

| Syntax | Method |
|---|---|
| `repr(x)`, the REPL, debuggers | `__repr__` |
| `len(x)` | `__len__` |
| `for a in x`, unpacking | `__iter__` |
| `x[i]` | `__getitem__` |
| `x == y` | `__eq__` (define `__hash__` too if it should work in sets and dict keys) |
| `x + y`, `x * 2`, `2 * x` | `__add__`, `__mul__`, `__rmul__` |
| `x @ y` | `__matmul__` |
| `with x:` | `__enter__`, `__exit__` |

Always write `__repr__`. It is what you see in a debugger and in test failures.

## Build it from scratch

[python_core.py](python_core.py) has one example of each idea, tested in [test_python_core.py](test_python_core.py).

`chunk_words` is the generator you will meet again in the RAG track. It holds one chunk at a time:

```python
for word in words:
    buffer.append(word)
    fresh += 1
    if len(buffer) == size:
        yield list(buffer)
        buffer = buffer[size - overlap:]   # keep the tail as the next chunk's start
        fresh = 0
if fresh:
    yield buffer
```

With `size=4, overlap=2`, the words `a b c d e f g` become `[a b c d]`, `[c d e f]`, `[e f g]`. The `fresh` counter stops it emitting a final chunk that contains only overlap. The test `test_chunk_words_is_lazy` feeds it an endless stream; it passes only because the function never tries to read everything first.

`Vector` implements the data-model table above in about 40 lines, which is enough to write `v + w`, `2 * v`, `v @ w` and `abs(v)`.

`Timer` takes its clock as a parameter. That small habit, passing in the things that touch the outside world, is what lets the test check an exact elapsed time without sleeping. You will see it throughout the course.

## In production

- For numeric vectors use NumPy (lesson 1.8), never a hand-written class. `Vector` is here to show how NumPy's syntax is possible.
- `itertools` has production versions of these helpers: `islice`, `chain`, `groupby`, `pairwise`, and `batched` from Python 3.12.
- `functools.lru_cache`, `contextlib.suppress`, `contextlib.ExitStack` and `pathlib.Path` are worth knowing by name.

## Pitfalls

- **Mutable default arguments.** `def add(item, items=[])` shares one list across all calls. Use `items=None` and create the list inside.
- **Reusing a generator.** The second loop over it silently does nothing. Convert to a list if you need two passes.
- **Membership tests on lists in loops.** Symptom: code that is fine on 100 items and hangs on 100,000.
- **`==` without `__hash__`.** Defining `__eq__` alone makes instances unhashable.
- **Modifying a list while iterating over it.** Iterate over a copy or build a new list.

## Exercises

See [exercises.md](exercises.md). Solutions: [python_core_solutions.py](python_core_solutions.py).

## Quiz

1. Why is `x in some_set` faster than `x in some_list`?
2. What does a function containing `yield` return when you call it?
3. In a `@contextmanager` function, where does the cleanup go, and why there?
4. Which methods make `2 * v` work for your class?
5. What is wrong with `def f(x, cache={})`?

<details>
<summary>Answers</summary>

1. A set hashes the item and checks one bucket; a list compares against every element.
2. A generator object. None of the body has run yet.
3. In a `finally` block after `yield`, so it runs even if the `with` body raises.
4. `__rmul__` (tried after `int.__mul__` fails), usually aliased to `__mul__`.
5. The dictionary is created once, when the function is defined, and shared by every call.

</details>

## Interview questions

1. **What is the difference between a list comprehension and a generator expression?** The first builds the whole list in memory; the second yields items lazily and can be consumed once. Use generators for large or streamed data.
2. **How would you process a 50 GB text file in Python?** Iterate over it lazily, line by line, through a chain of generators, batching at the end; never read it whole.
3. **What does `with` guarantee, and how do you implement it?** That `__exit__` runs on normal exit and on exceptions; a class with `__enter__`/`__exit__`, or `@contextmanager` with `try/finally`.
4. **What is the difference between `__repr__` and `__str__`?** `__repr__` is for developers and should be unambiguous; `__str__` is for users and falls back to `__repr__`.
