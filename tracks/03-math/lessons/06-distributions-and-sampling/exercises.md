# Exercises: 3.6 Distributions and sampling

Solutions are in [sampling_solutions.py](sampling_solutions.py). Use the lesson's logits `[3.0, 2.5, 1.0, 0.5, -2.0]` unless told otherwise.

## 0. By hand

Compute softmax of `[2, 1, 0]` on paper to three decimals (`e ≈ 2.718`, `e² ≈ 7.389`). Then compute it at temperature 0.5, which is the softmax of `[4, 2, 0]` (`e⁴ ≈ 54.598`).

<details>
<summary>Answers</summary>

At temperature 1: `7.389 + 2.718 + 1 = 11.107`, giving `0.665, 0.245, 0.090`. At temperature 0.5: `54.598 + 7.389 + 1 = 62.987`, giving `0.867, 0.117, 0.016`. The top token's share rose from 67% to 87%.

</details>

## 1. Entropy and temperature

Write `entropy_bits(probabilities)`: `−Σ p log₂ p`, skipping zeros. It measures how spread out a distribution is: 0 bits when one outcome is certain, `log₂ n` bits when `n` outcomes are equally likely. Compute it for the lesson's distribution at temperatures 0.2, 1.0 and 5.0. Lesson 3.7 develops this idea.

## 2. Find the temperature

Write `temperature_for_top_probability(logits, target)` that finds the temperature at which the most likely token has probability `target`. The top probability falls steadily as temperature rises, so use binary search (lesson 2.5). What temperature gives the top token 80%? 30%?

## 3. Repetition penalty

Models sometimes loop, repeating a phrase. Write `apply_repetition_penalty(logits, previous_tokens, penalty)` that lowers the score of every token already generated: divide positive logits by the penalty and multiply negative ones by it. Why not divide every logit?

<details>
<summary>Answer</summary>

Dividing a negative logit by a number above 1 moves it toward zero, which *raises* its probability. The two cases keep the adjustment pointing downward.

</details>

## 4. The Gumbel-max trick

Add independent Gumbel noise, `−log(−log(u))` for uniform `u`, to each logit and take the argmax. Write `gumbel_max_sample(logits, rng)` and check, over many draws, that the frequencies match `softmax(logits)`. This samples from a distribution without computing softmax at all, and is the basis of several training techniques.

## 5. A generation loop

Write `generate(logits_for, length, seed, **sampling)` where `logits_for(tokens)` plays the role of the model: given the tokens so far, it returns logits for the next. Use the lesson's `sample_next_token`. Test with a fake model that strongly prefers the token after the previous one, and show that temperature 0 gives a fixed sequence, the same seed gives the same sequence, and a high temperature gives a different one.

## 6. Tie-breaking

The lesson describes a bug in an early `top_k_filter`: with tied probabilities it kept more than `k` tokens. Write that buggy version from the description, then write a test with tied values that fails against it and passes against the lesson's. What general testing habit does this illustrate?

<details>
<summary>Answer</summary>

Test boundary cases, and ties and duplicates are boundary cases for anything that ranks or selects. Random inputs almost never contain exact ties, so a test built from random numbers would never have found it.

</details>

## 7. Stretch: sample size and the bell curve

Using `sample_means`, draw means of samples of size 1, 5, 30 and 200 from a skewed distribution, and plot a histogram of each. At what sample size does the histogram look like a bell? Check that the standard deviation of the means tracks `σ / √n`.
