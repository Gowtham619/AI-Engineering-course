# Exercises: 5.7 Small language models

Solutions are in [small_models_solutions.py](small_models_solutions.py).

## 0. By hand

1. A 3-billion-parameter model is stored at 4 bits. How large are its weights? At 16 bits?
2. It has 28 layers and a width of 3,072. How large is its KV cache for a 4,096-token context at 16 bits, with no sharing of key-value heads?
3. A laptop reads memory at 100 GB/s. What is the ceiling on tokens a second for that model at 4 bits?
4. A cascade's small model costs 0.1 of the large model and 30% of requests escalate. What is the cost relative to large-only?

<details>
<summary>Answers</summary>

1. 1.5 GB and 6 GB.
2. `2 × 28 × 4096 × 3072 × 2 bytes = 1.4 GB`.
3. `100 / 1.5`, about 67.
4. `0.1 + 0.3 × 1.0 = 0.4`.

</details>

## 1. The largest model for a device

Write `largest_model(ram_gb, bits, usable, reserve_gb)`: how many parameters fit in a usable fraction of memory after reserving some for the KV cache and runtime. Apply it to 8, 16 and 32 GB at 4 bits. The answer for an 8 GB phone looks generous. Name two reasons a real phone app could not use a model that large.

<details>
<summary>Answer</summary>

About 10B, 22B and 46B. On a phone, the operating system gives a single app far less than three quarters of memory and will close an app that takes too much; and a model that size would run at a few tokens a second, drain the battery and heat the device. Phone deployments use models of about 1B to 4B.

</details>

## 2. A router

Write `router(send_to_large, small_correct, large_correct, small_cost)`, in which each request pays for one model. In the lesson's experiment, route name questions to the large model and object questions to the small one. Compare accuracy and cost with the cascade at threshold 0.5. When is a router the better design?

<details>
<summary>Answer</summary>

Router: 91.3% at a cost of 0.45. Cascade: 99.0% at 0.64. The router is cheaper and faster because nothing is computed twice, and it is worse because it trusts the small model on every object question. A router is better when difficulty is predictable from the request itself and latency matters; a cascade is better when you can only tell that a request was hard after trying it.

</details>

## 3. Calibration

Write `calibration(confidence, correct, edges)`: for each band of confidence, the number of examples, the mean confidence and the accuracy. Run it on the small model. Is high confidence trustworthy? Which band is least reliable?

<details>
<summary>Answer</summary>

Above 0.7, 122 questions, all correct. Below 0.3, 24% correct, matching a mean confidence of 0.26. The 0.3 to 0.5 band is 54% correct at a mean confidence of 0.45. The signal is informative across the range, which is why the cascade works.

</details>

## 4. Tune and test separately

Write `split_evaluation(r, target)`: choose the cheapest threshold reaching the target on the even-numbered questions, then measure that threshold on the odd-numbered ones. Compare the two accuracies.

## 5. Your own numbers

Look up the current price per million tokens of one large and one small hosted model, and the hourly price of one cloud GPU. For a request of 1,500 input and 400 output tokens, compute the cost per request with each hosted model and the break-even volume for the GPU against each. Write down every assumption.

## 6. A three-level cascade

Add a medium model (2 layers, width 64) between the small and the large. Find thresholds for both steps that reach 98% accuracy, and compare the cost with the two-level cascade. Does the extra level pay for itself?

## 7. Stretch: run a real small model

With the user's agreement to the download, install Ollama, pull a model of about 1B to 3B parameters, and measure tokens a second on your machine. Compare with the bandwidth ceiling from this lesson. Then give it ten extraction tasks and ten multi-step reasoning tasks and note where it fails.
