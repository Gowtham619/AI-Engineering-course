# Exercises: 2.4 Stacks, queues and linked lists

Solutions are in [linear_structures_solutions.py](linear_structures_solutions.py).

## 1. Repair truncated JSON

A model's structured output was cut off at the token limit:

```
{"name": "Ada", "tags": ["x", "y"
```

Write `close_truncated_json(text)` that appends whatever closing brackets, and closing quote, are needed so that `json.loads` accepts the result. Requirements:

- Brackets inside string values must not count: `{"note": "use } and ] freely` needs `"}`.
- Escaped quotes inside strings must not end the string.
- Input with *mismatched* brackets, such as `{"a": [1, 2}`, is not a truncation; raise `ValueError`.

What can this not repair? Think about text cut off just after a colon or a comma.

<details>
<summary>Answer</summary>

It only balances brackets and quotes. `{"a": ` or `{"a": 1,` become `{"a": }` and `{"a": 1,}`, which are still invalid JSON. A complete repairer also has to drop a dangling key, colon or comma. Streaming JSON parsers handle this properly.

</details>

## 2. Days until warmer

Given daily temperatures, write `days_until_warmer(temperatures)` returning, for each day, how many days until a warmer one, or 0 if there is none. This is the lesson's monotonic stack storing distances instead of values.

## 3. A queue from two stacks

Write `QueueFromStacks` with `push` and `pop` using only two lists as stacks (`append` and `pop` from the end). Explain why `pop` is O(1) amortized even though it sometimes moves every item.

## 4. LRU cache with a linked list

Lesson 2.3 built an LRU cache on `OrderedDict`. Build `LinkedLRUCache` from a plain dictionary and your own doubly linked list, so that `get` and `put` are O(1). Use sentinel head and tail nodes; they remove every special case for an empty list. Add `keys_by_recency()` for testing.

Why must the list be doubly linked?

<details>
<summary>Answer</summary>

To unlink a node in O(1) you must update its predecessor's `next` pointer. With a singly linked list you would have to walk from the head to find the predecessor, which is O(n).

</details>

## 5. Linked-list practice

There is no reference solution for this one; check your answers against plain Python lists. Using the lesson's `Node`, write and test:

1. `nth_from_end(head, n)` in one pass, with two pointers `n` nodes apart.
2. `is_palindrome_list(head)` in O(1) extra space: find the middle, reverse the second half, compare, and restore the list.

## 6. Stretch: evaluate infix expressions

Write an evaluator for expressions such as `"2 + 3 * (4 - 1)"` using two stacks, one for numbers and one for operators, respecting precedence and parentheses. This is the shunting-yard algorithm.
