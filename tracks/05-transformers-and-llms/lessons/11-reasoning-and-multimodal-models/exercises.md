# Exercises: 5.11 Reasoning and multimodal models

Solutions are in [reasoning_and_vision_solutions.py](reasoning_and_vision_solutions.py).

## 0. By hand

1. A model answers a question correctly 60% of the time. With three samples and a majority vote, how often is the vote right? (All wrong samples give the same wrong answer.)
2. A request has 2,000 input tokens and a 500-token answer, priced at $3 and $15 per million tokens. What does it cost? What does it cost with 8,000 thinking tokens?
3. How many tokens is a 448 × 336 image at 14-pixel patches? A 1344 × 1008 image?
4. A 32 × 32 colour image is cut into 8 × 8 patches. How many patches, and how long is each flattened patch vector?

<details>
<summary>Answers</summary>

1. All three right, or exactly two: `0.6³ + 3 × 0.6² × 0.4 = 0.216 + 0.432 = 0.648`.
2. `(2,000 × 3 + 500 × 15) / 1e6 = $0.0135`. With thinking: `(6,000 + 8,500 × 15) / 1e6 = $0.1335`, about ten times more.
3. `32 × 24 = 768`, and `96 × 72 = 6,912`: three times each side, nine times the tokens.
4. 16 patches of `8 × 8 × 3 = 192` numbers.

</details>

## 1. How many votes?

Write `votes_needed(p, target)`: the smallest odd number of samples whose majority reaches the target accuracy. How many are needed for 99% when each sample is right 70% of the time? 90%? What does the function return for 40%, and why?

<details>
<summary>Answer</summary>

31 votes at 70%, 5 at 90%. At 40% it returns `None`: when a sample is more likely wrong than right, adding votes moves the majority toward the wrong answer. It is usually cheaper to make each sample better, with a stronger model or reasoning, than to buy 31 samples.

</details>

## 2. When wrong answers disagree

The table in the lesson assumes every wrong sample gives the same wrong answer. Write `simulate_vote(p, n, wrong_options)` in which a wrong sample picks one of several wrong answers at random, and the most common answer wins. With `p = 0.4` and 15 votes, compare one wrong option with twenty. Which case describes a maths problem, and which a yes-or-no question?

<details>
<summary>Answer</summary>

0.21 against 0.96. When errors scatter, the right answer can be the most common one even if it is given less than half the time. Open-ended numeric answers behave like this. A yes-or-no question has one wrong answer, so errors pile up, and voting helps only when `p` is above one half.

</details>

## 3. The price of thinking

Write `thinking_multiplier(input_tokens, thinking_tokens, answer_tokens)`: cost with thinking divided by cost without. For which kind of request is the multiplier small? Large?

## 4. Image budget

Write `images_that_fit(context_tokens, width, height, max_side, patch, reserve)`. How many phone photos fit in a 200,000-token context after resizing to 1,568 on the long side? How many 800 × 600 images? What does this imply for a "compare these 50 product photos" feature?

## 5. Where the chain breaks

Write `scratchpad_errors(model, strings)` for a scratchpad model: how often all ten steps are right, and how often the final answer equals the last step written. Run it on a model trained for only 300 steps. What do the two numbers together tell you?

<details>
<summary>Answer</summary>

All steps right 13% of the time, and the answer follows the last step 100% of the time. The model has learned to read its answer off its own scratchpad before it has learned to fill the scratchpad in correctly. Accuracy of the final answer is limited by the weakest step in the chain, and a confident final answer says nothing about whether the steps were right.

</details>

## 6. Longer chains

Train the scratchpad model on 10-bit strings and test it on 12-bit strings (you will need a longer context). Does the procedure generalize to lengths it has not seen? What does that suggest about the limits of learned reasoning procedures?

## 7. Patches and data

Run `train_vit` with patch sizes 4, 2 and 1 for 400 steps and for 3,000 steps. Does the ranking change with more training? Explain in terms of what the model must learn for itself at each patch size.

## 8. Stretch: a scratchpad for addition

Design a scratchpad format for adding two 6-digit numbers digit by digit, with carries written out. Train the small GPT with and without it and compare exact-match accuracy on unseen pairs. Which order should the digits be written in, and why?
