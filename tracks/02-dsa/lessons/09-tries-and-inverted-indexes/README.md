# 2.9 Tries and inverted indexes

**Time:** about 3 hours. **Prerequisites:** 2.2, 2.3, 2.6.

**After this lesson you can:**

- Build a trie and use it for prefix search and autocomplete
- Build an inverted index with positions
- Answer AND, OR and phrase queries by combining posting lists
- Explain why a search engine does not scan documents at query time

## Why it matters

These are the two data structures of text search. The inverted index is the heart of every keyword search engine, from Lucene and Elasticsearch to the BM25 implementation in lesson 7.2, which is this lesson's index plus a scoring function. Tries power autocomplete, and they appear inside tokenizers: matching the longest vocabulary entry at each position is a walk down a trie. This lesson is the bridge between the DSA track and the search and RAG tracks, and project P03 is built directly on it.

## Concept

### Trie

A trie (pronounced "try") is a tree in which each edge is labelled with one character. A word is a path from the root; words that share a prefix share the start of their path.

Inserting `sea`, `seat`, `send`:

```
(root)
  s
  e
 / \
a*  n
|   |
t*  d*          * marks the end of a word
```

Three things follow from the shape:

- **Lookup cost depends on the word's length, not on how many words are stored.** Checking a 6-letter word takes 6 steps whether the trie holds a hundred words or a hundred million.
- **Prefix queries are natural.** Walk down the prefix; everything below that node starts with it. A hash map cannot do this without scanning every key.
- **Shared prefixes are stored once.**

A node needs a flag for "a word ends here", because `sea` is a word and `se` is not, although both are paths. Storing a count instead of a flag gives frequency, which is what ranks autocomplete suggestions.

### Inverted index

A forward index maps documents to their words: it is the documents. An **inverted** index maps each word to the documents containing it:

```
Documents                              Inverted index
0: "the quick brown fox"               brown -> [0, 2]
1: "a quick guide to vector search"    fox   -> [0, 2]
2: "brown bears and the quick fox"     quick -> [0, 1, 2]
                                       vector-> [1]
```

Each word's list of document IDs is its **posting list**. Building the index costs one pass over the text. After that, a query touches only the posting lists of its own terms. A term that appears in 50 of a billion documents costs 50 steps to look up.

Posting lists are kept **sorted by document ID**. That is what makes combining them fast.

### Combining posting lists

| Query | Operation | How |
|---|---|---|
| `quick AND brown` | Intersection | Two-pointer merge of two sorted lists (lesson 2.2): O(n + m) |
| `quick OR vector` | Union | Merge, or a set |
| `quick AND NOT bears` | Difference | Merge, skipping matches |

Intersecting `quick → [0, 1, 2]` with `brown → [0, 2]`:

| Pointer a | Pointer b | Action |
|---|---|---|
| 0 | 0 | Equal: output 0, advance both |
| 1 | 2 | 1 < 2: advance a |
| 2 | 2 | Equal: output 2, advance both |

Result: `[0, 2]`.

For three or more terms, **start with the shortest lists**. The running result can only shrink, so beginning with the rarest term keeps every later intersection small. Intersecting a 10-item list with a million-item list first, then the result with another million-item list, is far cheaper than the reverse order.

### Phrase queries

`"quick brown"` must match the words next to each other, in order. Document IDs alone cannot tell you that, so the index also stores each term's **positions** within each document:

```
quick -> {0: [1], 1: [1], 2: [4]}
brown -> {0: [2], 2: [0]}
```

Document 0 has `quick` at position 1 and `brown` at position 2: adjacent, a match. Document 2 has `quick` at 4 and `brown` at 0: both present, not a phrase.

## Build it from scratch

[tries_index.py](tries_index.py), tested in [test_tries_index.py](test_tries_index.py).

Insertion into the trie creates nodes only where the path does not exist yet:

```python
def insert(self, word, count=1):
    node = self.root
    for char in word:
        node = node.children.setdefault(char, TrieNode())
    node.count += count
```

One test inserts `car`, `cart` and `care` and counts six nodes in total, not eleven.

Autocomplete walks to the prefix node, collects the words beneath it, and takes the top `k` by count with a heap (lesson 2.6):

```python
trie.complete("sea", k=3)     # ["search", "sea", "season"]
```

The index stores positions, and intersects shortest-first:

```python
def search_all(self, query):
    lists = sorted((self.postings(term) for term in tokenize(query)), key=len)
    result = lists[0]
    for postings in lists[1:]:
        result = intersect(result, postings)
        if not result:
            break
    return result
```

`search_phrase` first finds documents containing every term, then checks positions. The test confirms that `"quick brown fox"` matches and `"brown quick"` does not, although the same documents contain both words.

Lesson 7.2's `BM25Index` stores `term -> {doc_id: term frequency}`. That is this index with positions collapsed to counts, because ranking needs "how often", while phrase matching needs "where".

## In production

- **Lucene** (under Elasticsearch, OpenSearch and Solr) compresses posting lists heavily, adds skip pointers so intersection can jump ahead, and stores the term dictionary in a finite-state transducer, a compressed relative of the trie.
- **Analysis** (lowercasing, stemming, stop-word removal, synonyms) happens before indexing and must be identical at query time (lesson 7.3).
- **Autocomplete at scale** precomputes the top suggestions at each trie node so a query does not walk the whole subtree. Exercise 6 asks you to do this.
- **Tokenizers.** WordPiece-style tokenizers use greedy longest-match against the vocabulary, which is a trie walk. Exercise 4 builds it.
- **Postgres** offers GIN indexes, which are inverted indexes, for full-text search and array containment.
- Updating an inverted index in place is hard, so engines write new immutable segments and merge them in the background.

## Pitfalls

- **Confusing "is a prefix" with "is a word".** Without an end-of-word marker, `se` appears to be stored.
- **Trie memory.** A node per character with a dictionary of children is heavy in Python. Fine for vocabularies; too much for billions of strings without compression.
- **Unsorted posting lists.** The merge silently produces wrong results.
- **Intersecting in query order** instead of shortest-first.
- **Different tokenization at index time and query time.** Terms do not match and the result is empty.
- **Phrase search without positions.** You cannot add it later; positions must be stored when indexing.
- **Collecting every completion before ranking** on a common prefix. For `s` that may be most of the vocabulary.

## Exercises

See [exercises.md](exercises.md). Solutions: [tries_index_solutions.py](tries_index_solutions.py).

## Quiz

1. What determines the cost of looking up a word in a trie?
2. Why does a trie node need an end-of-word marker?
3. What does an inverted index map from and to?
4. Why are posting lists kept sorted?
5. For a three-term AND query, in what order should the lists be intersected, and why?
6. What extra information does a phrase query need?

<details>
<summary>Answers</summary>

1. The length of the word.
2. A path can exist because it is the prefix of longer words without being a word itself.
3. From each term to the documents that contain it.
4. So two lists can be combined in a single linear merge.
5. Shortest first, so intermediate results stay as small as possible.
6. The positions of each term within each document.

</details>

## Interview questions

1. **Design autocomplete for a search box.** A trie keyed by characters with frequencies; top-k per prefix, precomputed at nodes for speed; mention updates, personalization and typo tolerance as extensions.
2. **How does a search engine answer a query in milliseconds over billions of documents?** An inverted index built ahead of time; only the query terms' posting lists are read; sorted lists merged with skipping; top-k with a heap; sharding.
3. **Implement the intersection of two sorted lists. What if one is much longer?** Two pointers in O(n + m); with a large size difference, binary search or galloping in the long list gives O(n log m).
4. **Trie or hash map?** Hash map for exact lookups: simpler and faster. Trie when you need prefix queries, ordered traversal or longest-prefix matching.
5. **How would you support phrase and proximity queries?** Positional postings; check offsets between consecutive terms; note the index size cost.
6. **How does this relate to BM25 and RAG?** BM25 scores documents using term frequencies and document frequencies read from the inverted index; hybrid retrieval runs it beside vector search.
