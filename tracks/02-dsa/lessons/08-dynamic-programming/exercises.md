# Exercises: 2.8 Dynamic programming

Solutions are in [dynamic_programming_solutions.py](dynamic_programming_solutions.py). For each, write the subproblem definition as one sentence before any code.

## 1. Maximum subarray

Write `max_subarray(numbers)` returning the largest sum of any non-empty contiguous run. Subproblem: the best run *ending exactly at* position `i`. It either extends the best run ending at `i − 1` or starts fresh at `i`. O(n) time, O(1) space.

## 2. Word error rate

Write `word_error_rate(reference, hypothesis)`: the word-level edit distance divided by the number of words in the reference. Reuse the lesson's `edit_distance`, which already accepts lists. Can the result exceed 1.0?

<details>
<summary>Answer</summary>

Yes. A hypothesis much longer than the reference needs many deletions, so the distance can exceed the reference length. It is an error rate, not a percentage of words wrong.

</details>

## 3. ROUGE-L

Write `rouge_l(reference, candidate)` returning the F1 score based on the longest common subsequence of words: precision is LCS length over candidate length, recall is LCS length over reference length.

Compute it for the reference "the cat sat on the mat" and two candidates: "the cat lay on a mat" and "mat the on sat cat the". What does the second result tell you about what ROUGE-L does and does not measure?

<details>
<summary>Answer</summary>

The scrambled candidate contains exactly the reference's words but scores only 0.5, because ROUGE-L rewards words in the same order. Conversely, a fluent paraphrase with different words scores near zero although it means the same. Word-overlap metrics measure surface similarity, not meaning, which is why LLM evaluation also uses model-based judges (Track 6).

</details>

## 4. Word segmentation

Write `can_segment(text, vocabulary)` that splits a string with no spaces into vocabulary words, returning the list of words or `None`. Subproblem: can the first `i` characters be segmented? Store, for each reachable `i`, where its last word started, and walk back to recover the words.

## 5. Longest increasing subsequence

Write `longest_increasing_subsequence(numbers)` returning its length. Subproblem: the longest increasing subsequence *ending at* position `i`. The O(n²) solution is fine.

## 6. Reduce the memory

The lesson's `edit_distance` stores the whole table. Rewrite it to keep only two rows, and check it gives the same answers. What can you no longer do?

<details>
<summary>Answer</summary>

Recover the sequence of edits. Walking back needs the full table. If you only need the distance, two rows are enough.

</details>

## 7. Stretch: show the edits

Extend `edit_distance` to return the list of operations, such as `("substitute", "k", "s")`, by walking back through the table. This is the core of a `diff` tool, and a useful way to display how a model's answer differs from a reference.
