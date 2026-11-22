# Exercises: 6.7 Prompt optimization

Solutions are in [optimizer_solutions.py](optimizer_solutions.py).

## 0. By hand

1. A search space has 6 on-off switches and a choice of 0, 2 or 4 examples from a pool of 50. How many configurations are there if the examples are just a count? If which examples are chosen matters?
2. Each configuration is scored on 100 development tickets. How many model calls does exhaustive search over the first space cost?
3. Greedy search on 6 switches stops after 3 improvements. How many configurations did it score at most?

<details>
<summary>Answers</summary>

1. `2^6 × 3 = 192`. With choice of examples: `2^6 × (1 + C(50,2) + C(50,4)) = 64 × (1 + 1,225 + 230,300)`, about 14.8 million: exhaustive search is out of the question.
2. `192 × 100 = 19,200`.
3. The start, then 6 candidates in each of 4 rounds (3 that improved and a last that did not): `1 + 4 × 6 = 25`.

</details>

## 1. Successive halving

Write `successive_halving(score, candidates, dev, start)` and compare it with exhaustive search over all 32 combinations of parts. How many calls does each spend, and do they choose equally good prompts?

## 2. An honest number

Write `honest_score(score, chosen, dev_a, dev_b)`. Search on `dev_a`, and compare the chosen prompt's score on `dev_a`, on `dev_b` and on the test set. Explain the ordering.

<details>
<summary>Answer</summary>

98%, 96% and 87%. The search chose the prompt that did best on `dev_a`, so that score includes luck in its favour. `dev_b` is unseen by the search but drawn from the same 100 development tickets. The test set is the farthest from what was optimized and gives the lowest, most honest number.

</details>

## 3. Search the wording

Write `wording_search(score, base, dev)` over several phrasings of the output instruction. Which phrasing loses, and why?

## 4. The cost of overfitting

Repeat the small-development-set experiment for sizes 10, 25, 50 and 100, with three different random samples of each size. Plot the gap between development and test scores against size. At what size does the gap stop mattering?

## 5. Model-proposed edits

Write an optimizer step that collects the 10 development failures of the current prompt and asks a model (with `MockLLM` scripted to return a candidate rule) for one new instruction that would fix them. Add the rule as a part, score it, and keep it only if the development score rises beyond the noise floor (lesson 6.6).

## 6. Stretch: DSPy

With the user's agreement to the installation and the cost, express the ticket task as a DSPy signature and module, optimize it with a few-shot optimizer on 100 training tickets, and evaluate on the lesson's 300 test tickets. Compare with the greedy search.
