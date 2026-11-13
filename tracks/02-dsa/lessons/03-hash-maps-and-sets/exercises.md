# Exercises: 2.3 Hash maps and sets

Solutions are in [hashing_solutions.py](hashing_solutions.py).

## 1. Longest consecutive run

Write `longest_consecutive(numbers)` returning the length of the longest run of consecutive integers in an unsorted list: `[100, 4, 200, 1, 3, 2]` gives 4. Sorting would be O(n log n); do it in O(n) with a set. Hint: only start counting from a number whose predecessor is absent.

## 2. Top-k frequent in linear time

Write `top_k_frequent(items, k)` returning the `k` most common items. A heap gives O(n log k) (lesson 2.6). Find the O(n) method: an item's count is at most `len(items)`, so counts can index an array of buckets.

## 3. Isomorphic strings

Write `is_isomorphic(a, b)`: can `a` be turned into `b` by replacing each letter consistently, with no two letters mapping to the same one? `"egg"` and `"add"` are isomorphic; `"ab"` and `"aa"` are not. You need two maps. Why?

<details>
<summary>Answer</summary>

One map checks that each letter of `a` always becomes the same letter of `b`. It does not stop two different letters of `a` becoming the same letter of `b`. The reverse map catches that.

</details>

## 4. A prompt cache

Write `PromptCache(call)` where `call(system, prompt)` is an expensive function returning a reply. `cache.complete(system, prompt)` must call it once per distinct request and return the stored reply afterwards, counting hits and misses. Build the key with `hashlib.sha256`.

Make sure `("ab", "c")` and `("a", "bc")` produce different keys. Then list everything a real model call's cache key would need to include.

<details>
<summary>Answer</summary>

The model name and version, the system prompt, every message with its role, tool definitions, and any setting that changes output such as the token limit or reasoning effort. Missing any of them returns an answer generated under different conditions.

</details>

## 5. Break the hash map

Using the lesson's `HashMap`, insert 2,000 keys of a class whose `__hash__` always returns 1, and time 2,000 lookups. Compare with 2,000 normal string keys. What complexity do you observe, and what does it tell you about choosing `__hash__` for your own classes?

## 6. Stretch: time-to-live

Extend the lesson's `LRUCache` so each entry expires `ttl` seconds after it was written. Take the clock as a parameter. Should a read of an expired entry count as a hit or a miss?
