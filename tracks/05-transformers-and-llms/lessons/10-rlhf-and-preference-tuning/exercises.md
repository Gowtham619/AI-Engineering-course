# Exercises: 5.10 RLHF and preference tuning

Solutions are in [preference_tuning_solutions.py](preference_tuning_solutions.py).

## 0. By hand

1. A reward model scores response A at 2.0 and response B at 0.5. Under the Bradley-Terry model, how likely is A to be preferred?
2. Before any DPO training, the policy equals the reference. What is the margin, and what is the loss?
3. After some training, for one pair: `log π(c) = -20`, `log π_ref(c) = -24`, `log π(r) = -30`, `log π_ref(r) = -25`. Compute the margin and the loss with `β = 0.1`.
4. Each annotator is right 90% of the time, independently. How often do two annotators agree on a pair?

<details>
<summary>Answers</summary>

1. `sigmoid(1.5) = 0.82`.
2. Zero, so the loss is `-ln(0.5) = 0.693`.
3. Margin `= (-20 + 24) - (-30 + 25) = 4 + 5 = 9`. Loss `= -ln sigmoid(0.9) = 0.34`.
4. Both right or both wrong: `0.9² + 0.1² = 0.82`.

</details>

## 1. Bradley-Terry

Write `preference_probability(reward_a, reward_b)`. If every reward had 10 added to it, what would change?

<details>
<summary>Answer</summary>

Nothing. Only differences enter the formula, so rewards have no meaningful zero. This is why a reward is compared with a baseline during policy optimization.

</details>

## 2. Annotator agreement

Write `annotator_agreement(stories, n, noise)`: two simulated annotators label the same decisive pairs, and you report how often they agree. Compare the result with the reward model's 93% agreement with the true rule. How can a model trained on noisy labels be more accurate than the labels?

<details>
<summary>Answer</summary>

82.2%. Each label is wrong 10% of the time, and the errors are independent of the story. The reward model fits what is consistent across a thousand labels, and independent noise has no consistent direction. This works for random noise. A *systematic* bias in the annotators would be learned faithfully.

</details>

## 3. How far did it move?

Write `kl_from_reference(policy, reference, tokenizer, n)`: sample stories from the policy and average `log π(story) - log π_ref(story)`. What is the value for a model compared with itself? Compute it for each tuned policy in the lesson.

## 4. Sweep the penalty

Write `penalty_sweep` over penalty weights 0, 0.03, 0.1, 0.3 and 1.0, reporting the happy rate, the valid rate, the KL from the base model and one sample for each. Which weight would you ship? What would you measure, beyond these columns, before deciding?

<details>
<summary>Answer</summary>

0.1 or 0.3: nearly all stories are happy and validity is intact. Before shipping, measure things that were not optimized and could have drifted: diversity of names, animals and objects; story length; whether "happy" now appears in odd places; and a human check of a sample. The valid rate is itself a rule you happened to have. Real tasks rarely have one.

</details>

## 5. A worse reward model

Train the reward model on 100 comparisons instead of 1,000, then run policy gradient with a penalty of 0.1. Report the reward model's held-out agreement, the mean reward during training, and the happy and valid rates afterwards. Does a rising reward mean the policy improved?

## 6. DPO settings

Run DPO with `β` of 0.5, 2 and 8 and learning rates of `3e-5`, `1e-4` and `3e-4`. Tabulate happy and valid rates. Then double the number of prompts used to build pairs. Which change helps most?

## 7. Cleaner pairs

The lesson's DPO pairs differ in many ways besides the feeling. Build pairs that differ *only* in the feeling word: take a real story, and make the rejected version by swapping "happy" for another feeling. Train DPO on these. Compare the happy and valid rates with the lesson's result, and explain the difference.

## 8. Stretch: a different preference

Change the annotators' rule to prefer shorter stories. Run the full pipeline. What does reward hacking look like for this preference when the penalty is removed?
