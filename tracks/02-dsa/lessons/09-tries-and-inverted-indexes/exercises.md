# Exercises: 2.9 Tries and inverted indexes

Solutions are in [tries_index_solutions.py](tries_index_solutions.py). Reuse the lesson's `Trie` and `InvertedIndex`.

## 1. Longest common prefix

Write `longest_common_prefix(words)` using a trie: insert the words, then walk down from the root for as long as there is exactly one child and no word has ended. Why must you stop where a word ends? Try `["car", "cart"]`.

## 2. Wildcard search

Write `matches_pattern(trie, pattern)` returning the stored words that match a pattern in which `.` stands for any single character: `c.t` matches `cat`, `cot`, `cut`. Use recursion that branches over all children at a `.`.

## 3. Exclusion

Write `search_without(index, include, exclude)` returning documents that contain every `include` term and none of the `exclude` terms.

## 4. Longest-match tokenization

Given a trie of vocabulary pieces, write `longest_token_match(text, vocabulary)` that splits text greedily: at each position take the longest piece in the vocabulary that matches, and if none does, emit the single character. With pieces `un`, `believ`, `able`, the text `unbelievable` becomes `["un", "believ", "able"]`.

This is how WordPiece tokenizers segment words. Find an input where greedy longest-match gives a worse split than another choice would.

<details>
<summary>Answer</summary>

With pieces `abc`, `ab` and `cd`, and the text `abcd`: greedy takes `abc` and is then stuck on `d`, which is not in the vocabulary, while `ab` + `cd` covers the whole text. Greedy matching is fast and not always optimal; lesson 2.8's word segmentation finds a full split whenever one exists.

</details>

## 5. Term frequencies

Write `term_frequencies(index, term)` returning `{doc_id: count}` for a term, using the stored positions. Together with the number of documents that contain the term, what ranking function can you now compute?

## 6. Stretch: fast autocomplete

`complete` walks the entire subtree under a prefix. Change the trie so every node stores its top 5 completions, updated on insert, and `complete` just reads them. Measure the difference on a vocabulary of 100,000 words for the prefix `s`. What did you trade?

<details>
<summary>Answer</summary>

Memory and insert time for query time. Every node now holds up to five words, and each insert updates every node along its path. For autocomplete, which is read far more often than written and must respond within a keystroke, that is the right trade.

</details>
