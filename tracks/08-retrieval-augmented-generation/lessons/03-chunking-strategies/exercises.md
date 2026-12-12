# Exercises: 8.3 Chunking strategies

Solutions are in [chunking_solutions.py](chunking_solutions.py).

## 0. By hand

1. A 2,000-character document is cut into 400-character windows with 100 characters of overlap. How many chunks, and how many characters are indexed in total?
2. With a 300-token context budget, how many chunks of 70 tokens fit? Of 160 tokens?
3. Chunk this text recursively with a 60-character limit, splitting on blank lines, then lines, then ". ":

```
Warranty
The phone has a 24-month warranty. It covers defects.

Reset
Hold the power button for 10 seconds.
```

<details>
<summary>Answers</summary>

1. Windows start at 0, 300, 600, ..., 1,800: 7 chunks. The last window, 1,800 to 2,000, holds 200 characters, so 6 × 400 + 200 = 2,600 characters are indexed, 30% more than the document.
2. 4 and 1 (rounding down).
3. The first block (64 characters with its line breaks) is over 60, so it splits on lines: "Warranty", then "The phone has a 24-month warranty. It covers defects.", and these merge only while under 60 (they do not together); the second block, "Reset\nHold the power button for 10 seconds." (44 characters), stays whole. Result: "Warranty", "The phone has a 24-month warranty. It covers defects.", "Reset\nHold the power button for 10 seconds."

</details>

## 1. Size at a fixed budget

Write `size_sweep(docset, sizes, budget)` for the recursive chunker. Where is the best size, and why do both very small and very large sizes lose?

## 2. Is the difference real?

Write `per_question_accuracy` and `mcnemar`, and compare fixed 300 with and without overlap, and overlap with recursive, each at the 200-token budget. Which differences are significant?

<details>
<summary>Answer</summary>

Overlap against none: 0.70 against 0.56, p = 0.001. Recursive against overlap: 0.77 against 0.70, p = 0.006. Both are real. With 142 questions, differences of two or three points (such as semantic against recursive) are not.

</details>

## 3. A model-written context

Instead of prepending the title and heading, prepend a sentence built from the document, such as "This passage is from the Atlas tablet user guide, section Warranty, about the 12-month warranty." (write it with a template, as a stand-in for a model). Does it beat the title-and-heading version? What would a real model-written context add?

## 4. Tables

Make the recursive chunker never split a Markdown table, and never put a table row in a chunk without the header row. Measure specification questions before and after.

## 5. Budget sensitivity

Repeat the main comparison at budgets of 100, 200 and 400 tokens. Does the ranking of chunkers change?

## 6. Stretch: real documents

With the user's agreement to the download, take a long real document (for example a public product manual or a long Wikipedia article), write ten questions with their answer passages, and compare recursive and semantic chunking on it. Does semantic chunking help on long prose?
