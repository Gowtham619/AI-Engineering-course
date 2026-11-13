# Exercises: 1.1 Python core in one sitting

Solutions are in [python_core_solutions.py](python_core_solutions.py).

## 1. Sliding window

Write a generator `sliding_window(items, n)` that yields every run of `n` consecutive items as a tuple: `sliding_window("abcd", 2)` gives `("a","b")`, `("b","c")`, `("c","d")`. It must work on any iterable, including a generator, so you cannot index into it. Hint: `collections.deque` has a `maxlen`.

## 2. Top-k words

Write `top_k_words(text, k, stop_words=frozenset())` that returns the `k` most frequent words with their counts, ignoring case and skipping stop words. Why is the default a `frozenset` and not a `set`?

<details>
<summary>Answer</summary>

A default value is created once and shared across calls. A mutable default could be changed by one call and affect the next; an immutable one cannot.

</details>

## 3. Temporary environment variable

Write a context manager `temp_env(name, value)` that sets an environment variable inside the `with` block and restores the previous state afterwards, including the case where the variable did not exist before, and the case where the block raises.

## 4. Order-preserving dedupe

Write `dedupe(items)` that removes duplicates but keeps the first occurrence of each item in its original position. `set` loses the order; find the one-line alternative.

## 5. Stretch: extend Vector

Add subtraction, negation and a `cosine(other)` method to `Vector`. Then make `Vector(1, 2) + [1, 2]` raise a clear `TypeError` instead of an obscure one.
