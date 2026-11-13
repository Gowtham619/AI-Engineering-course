# 2.3 Hash maps and sets

**Time:** about 3 hours. **Prerequisites:** 2.1, 2.2.

**After this lesson you can:**

- Explain how a hash map achieves O(1) average lookups, and when it does not
- Build one from scratch with collision handling and resizing
- Apply the "have I seen what I need?" pattern to pair, grouping and subarray problems
- Build an LRU cache and say what makes a good cache key

## Why it matters

The hash map is the most useful data structure in practice and the most common answer to "can you do better than O(n²)?" In AI systems it is everywhere: a tokenizer's vocabulary maps strings to IDs, an inverted index maps terms to documents, deduplicating a training set uses a set of hashes, and every cache, from a response cache to an embedding cache, is a hash map with an eviction rule.

## Concept

### How a hash map works

A hash map stores key-value pairs in an array of **buckets**. To find a key's bucket it computes a **hash**, an integer derived from the key, and takes it modulo the number of buckets.

```
buckets: 8                    hash("cat") % 8 = 3
[0] -> []
[1] -> [("dog", 2)]
[2] -> []
[3] -> [("cat", 1), ("owl", 9)]    <- a collision: two keys, one bucket
...
```

Looking up `"cat"` computes the hash, goes straight to bucket 3 and compares against the few keys there. No scanning of the whole table: that is where O(1) comes from.

Two things keep it fast:

- **Collisions** are inevitable: different keys can land in the same bucket. With *separate chaining*, each bucket holds a short list, and equality separates the keys.
- **Resizing.** The *load factor* is items divided by buckets. When it passes a threshold (0.75 here), the table doubles and every key is re-placed. Buckets stay short, and as with the dynamic array in lesson 2.1, the occasional O(n) resize averages out to O(1) per insert.

The worst case is O(n): if every key lands in one bucket, a lookup scans all of them. Good hash functions make that vanishingly unlikely for ordinary data.

### What can be a key

A key must be **hashable**: its hash must never change, and equal keys must have equal hashes. Strings, numbers and tuples of hashables qualify. Lists and dicts do not, because they can change. To use one as a key, convert it to something immutable: a tuple, a frozenset, or a canonical string.

### A set is a hash map without values

`x in some_set` is O(1). Use a set whenever the question is membership or uniqueness.

### The patterns

**Seen-before lookup.** While scanning, store what you have seen so a later element can ask about it in O(1). Two-sum on unsorted input: for each number, check whether `target - number` has already appeared.

**Group by canonical key.** Map each item to a key that is identical for items that belong together. Anagrams share their sorted letters; near-duplicate documents share their normalized text.

**Prefix sums in a map.** To count contiguous runs that sum to `target`, track the running total `S`. A run ending here sums to `target` exactly when some earlier running total equals `S − target`. Count earlier totals in a dictionary. Worked example for `[1, 2, 3]`, target 3:

| Number | Running total | Looking for (total − 3) | Earlier totals seen | Runs found |
|---|---|---|---|---|
| start | 0 | | {0: 1} | |
| 1 | 1 | −2 | {0: 1, 1: 1} | 0 |
| 2 | 3 | 0 | {0: 1, 1: 1, 3: 1} | 1 (`[1, 2]`) |
| 3 | 6 | 3 | ... | 1 (`[3]`) |

Unlike a sliding window, this works with negative numbers.

### Caches and LRU eviction

A cache is a hash map from a request to its result. It must be bounded, or it grows forever. **Least recently used** (LRU) eviction drops the entry that has gone longest without being read, on the theory that recently used things will be used again. It needs two operations in O(1): find an entry by key, and move it to the "most recent" position.

## Build it from scratch

[hashing.py](hashing.py) starts with `HashMap`, a working dictionary in about 60 lines:

```python
def _bucket(self, key):
    return self._buckets[hash(key) % len(self._buckets)]

def put(self, key, value):
    bucket = self._bucket(key)
    for i, (existing, _) in enumerate(bucket):
        if existing == key:
            bucket[i] = (key, value)      # overwrite
            return
    bucket.append((key, value))
    self._size += 1
    if self._size > 0.75 * len(self._buckets):
        self._resize()
```

Two tests in [test_hashing.py](test_hashing.py) are worth reading. One inserts 10,000 keys into a table that starts with 4 buckets and asserts the longest bucket stays at 8 or fewer; without resizing it would hold about 2,500. The other uses keys that all return the same hash, forcing every key into one bucket, and shows that lookups still return the right values: equality, not the hash, decides identity.

The rest of the file is the patterns: `two_sum`, `group_anagrams`, `count_subarrays_with_sum`, `dedupe_documents` and an `LRUCache` built on `OrderedDict`.

## In production

- Python's `dict` uses open addressing rather than chaining and preserves insertion order; the principles are the same.
- `collections.Counter` and `defaultdict` cover counting and grouping. `functools.lru_cache` is a ready-made LRU cache for function results.
- **Caching model calls.** The key must include everything that affects the output: the model name, the system prompt, the messages and any settings. Hash a canonical serialization, such as JSON with sorted keys. Exercise 4 builds this. This is exact-match caching; *semantic* caching, which matches similar prompts by embedding, is in lesson 13.5.
- **Deduplicating datasets.** Exact duplicates are found with a set of content hashes. Near-duplicates need normalization first, or techniques such as MinHash.
- Python randomizes string hashes per process, so never store `hash(text)` or compare it across runs. Use `hashlib` for anything persistent.

## Pitfalls

- **Mutable keys.** A list as a key raises `TypeError`; an object whose hash changes after insertion is silently lost in the table.
- **An incomplete cache key.** Leaving out the system prompt or the model returns one configuration's answer for another. This is a real and hard-to-notice production bug.
- **An unbounded cache.** It is a memory leak with a nicer name.
- **Assuming O(1) is free.** Hashing a long string is O(length). A dictionary lookup on a 10,000-character key is not instant.
- **Relying on `hash()` across processes**, as above.
- **Using a list for membership tests** in a loop: lesson 2.1's hidden O(n²).

## Exercises

See [exercises.md](exercises.md). Solutions: [hashing_solutions.py](hashing_solutions.py).

## Quiz

1. What two steps turn a key into a bucket?
2. What happens when two different keys land in the same bucket?
3. Why does the table resize, and why is insertion still O(1) on average?
4. Why can a list not be a dictionary key?
5. Which technique counts subarrays summing to a target when numbers may be negative?
6. What must an LRU cache do in O(1)?

<details>
<summary>Answers</summary>

1. Compute the hash, then take it modulo the number of buckets.
2. Both are stored in that bucket; lookups compare keys by equality to tell them apart.
3. To keep buckets short as items are added. Doubling makes resizes rare enough that their cost averages out.
4. It is mutable, so its hash could change after it was stored, and it would be looked for in the wrong bucket.
5. Running totals stored in a hash map (prefix sums).
6. Look up an entry by key, mark it as most recently used, and evict the least recently used.

</details>

## Interview questions

1. **How does a hash map work, and what is its worst case?** Hash, bucket, collision handling, load factor and resizing; O(1) average, O(n) when many keys collide.
2. **Two-sum on an unsorted array.** One pass with a map from value to index; O(n) time and space. Contrast with the sorted two-pointer version.
3. **Design an LRU cache.** A dictionary plus a doubly linked list, or an ordered dictionary; both operations O(1). Lesson 2.4 builds the linked-list version.
4. **How would you cache LLM responses?** A key covering every input that changes the output; a bounded store with an eviction policy and a time-to-live; skip caching for non-deterministic or personalized requests; measure the hit rate.
5. **How would you remove duplicates from a 100 GB text dataset?** Stream it, hash each normalized record, keep a set of hashes; if the set does not fit in memory, partition by hash or use a Bloom filter.
