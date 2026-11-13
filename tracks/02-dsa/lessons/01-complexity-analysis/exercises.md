# Exercises: 2.1 Complexity analysis

Solutions are in [complexity_solutions.py](complexity_solutions.py).

## 1. Read the complexity

Give the time complexity of each function in terms of `n = len(items)`.

```python
def a(items):
    return items[0] + items[-1]

def b(items):
    total = 0
    for x in items:
        for y in items[:10]:
            total += x * y
    return total

def c(items):
    result = []
    for x in items:
        if x not in result:
            result.append(x)
    return result

def d(items):
    n = len(items)
    while n > 1:
        n //= 2
    return n

def e(items):
    return sorted(items)[:10]

def f(items):
    text = ""
    for x in items:
        text += str(x)
    return text
```

<details>
<summary>Answers</summary>

`a` is O(1). `b` is O(n): the inner loop is at most 10 steps whatever `n` is. `c` is O(n²): `x not in result` scans a list. `d` is O(log n). `e` is O(n log n): the sort dominates. `f` is O(n²) in the worst case, because each `+=` may copy the whole string so far; `"".join(...)` is O(n).

</details>

## 2. Count the calls

Write `fib_naive(n)` returning both the n-th Fibonacci number and the number of function calls it took, using plain recursion. Then write `fib_memo(n)` that caches results and returns the same pair. Compare the call counts for `n = 20`. By what factor does the naive count grow when `n` increases by 1?

## 3. Constant-time range sums

Write a class `PrefixSums(values)` with a method `range_sum(start, end)` that returns `sum(values[start:end])` in O(1). Building the object may take O(n). What did you trade for the speed?

## 4. Remove a hidden loop

This is O(n × m). Rewrite it as `common_items_fast` in O(n + m), keeping the order of `a`.

```python
def common_items(a, b):
    return [item for item in a if item in b]
```

## 5. Stretch: measure the built-ins

Use `doubling_ratios` to measure `sorted`, `list.insert(0, x)` in a loop, and `x in list` in a loop. Do the ratios match the documented complexities? Explain any that do not, remembering that timing small inputs is noisy.
