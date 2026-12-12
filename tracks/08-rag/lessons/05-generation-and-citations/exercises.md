# Exercises: 8.5 Generation and citations

Solutions are in [grounded_solutions.py](grounded_solutions.py).

## 0. By hand

Sources: [1] "The Vela speaker comes with an 18-month warranty." [2] "A full charge of the Vela speaker lasts about 20 hours."

For each answer to "what warranty does the Vela speaker come with", give its claim terms, whether it is grounded, and whether its citation is correct.

1. "The warranty of the Vela speaker is 18 months. [1]"
2. "The warranty of the Vela speaker is 18 months. [2]"
3. "The warranty of the Vela speaker is 24 months. [1]"
4. Ordering 6 retrieved passages with edges ordering: write the ranks in position order.

<details>
<summary>Answers</summary>

1. {18, month}; grounded (source 1); citation correct.
2. {18, month}; grounded (source 1); citation wrong, repairable to [1].
3. {24, month}; not grounded; citation wrong; the guard replaces it with a refusal.
4. Ranks 1, 3, 5, 6, 4, 2.

</details>

## 1. Show the evidence

Write `evidence(reply, question, chunks)` that returns the first source sentence containing every claim term, with its number. When would quoting evidence mislead a user?

## 2. Measure the guard

Write `guard_confusion` over all questions, prompting without the refusal instruction, and count wrong answers flagged and missed and right answers flagged, by question kind. Why does the guard miss most wrong multi-hop answers?

<details>
<summary>Answer</summary>

Those answers give the warranty (or other fact) of the product named in the question instead of its charger partner. The value really is in a source, so the answer is grounded, just not correct.

</details>

## 3. Negations

Extend `check_answer` to flag answers containing "not", "no" or "never" unless a supporting source contains the same negation in a sentence that also contains the other claim terms. Measure the effect on the 12 unanswerable questions and on single-fact answers.

## 4. Sentence-level citations

Make answers with two sentences (for example, ask for battery life and warranty together), require a citation per sentence, and verify each sentence separately.

## 5. Context size

Repeat experiment 2 with 6 and 20 sources. How does the size of the middle-third loss change in the simulator, and what would you expect from a real model?

## 6. Stretch: a model judge

With the user's agreement to the cost, set `AICOURSE_LLM=claude` and ask the model "Is every claim in the answer supported by the sources? Answer yes or no." for the 7 flagged citations and the 7 invented answers. Does it catch the paraphrase false alarms and the invented negation?
