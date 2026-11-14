# Exercises: 5.8 Fine-tuning

Solutions are in [fine_tuning_solutions.py](fine_tuning_solutions.py).

## 0. By hand

1. A linear layer maps 4,096 inputs to 4,096 outputs. How many weights does it have? How many does a LoRA adapter of rank 8 on it have?
2. A model has 32 blocks and you adapt four such layers in each. How many trainable parameters in total? What fraction of an 8-billion-parameter model is that?
3. For each problem, choose prompting, retrieval or fine-tuning: (a) answers must cite this week's price list; (b) outputs must always follow a 30-field internal report format that the prompt keeps getting slightly wrong; (c) the model answers in too formal a tone; (d) a classifier prompt works but costs too much at 10 million calls a day.

<details>
<summary>Answers</summary>

1. 16,777,216 and `8 × (4096 + 4096) = 65,536`.
2. `32 × 4 × 65,536 = 8.4` million, about 0.1%.
3. (a) Retrieval. (b) Fine-tuning, or constrained decoding (5.6) for the structure. (c) Prompting first. (d) Fine-tune a small model.

</details>

## 1. Count before you build

Write `lora_parameters(d_in, d_out, r)` and `lora_fraction(d_model, n_layer, r, layers_per_block, total_parameters)`. Check them against the adapter in the lesson: 18,432 of 391,008.

## 2. Memory

Write `tuning_memory_gb(parameters, trainable_fraction, weight_bits)`: the weights, plus a gradient and two Adam moments at 32 bits each for the trainable part. Compare full fine-tuning, LoRA and QLoRA for an 8B model. What is missing from this estimate?

<details>
<summary>Answer</summary>

112 GB, about 16 GB and about 4 GB. Missing: activations saved for the backward pass, which grow with batch size, sequence length and depth, and are often the largest part for LoRA. Gradient checkpointing trades compute for that memory.

</details>

## 3. Rank

Write `rank_sweep` and run it for ranks 1, 2, 4, 8 and 16. Where does accuracy stop improving much? What does a low rank's failure tell you about the task?

## 4. What the loss covers

Fine-tune the same adapter twice, with `answer_only=True` and `answer_only=False`. Explain the difference in accuracy by counting: about how many tokens per example carry the task in each case?

<details>
<summary>Answer</summary>

93.5% against 53.0%. An example is about 35 tokens of which 2 are the answer and end marker. With the whole sequence in the loss, about 94% of the gradient signal is about reproducing story and question text, which the base model mostly knows already and which does not teach answering.

</details>

## 5. Replay

Write `fine_tune_with_replay`: full fine-tuning in which each step adds the loss on a batch of the original story data. Compare task accuracy and story loss with plain full fine-tuning. Use training stories for the replay, not the held-out ones you measure on.

<details>
<summary>Answer</summary>

Without replay: 83.0% and a story loss of 5.268. With replay: 84.0% and 0.478. The model keeps its original ability at no cost to the new one. When the original data is unavailable, a sample of general-purpose data or the base model's own outputs is used instead.

</details>

## 6. Which layers?

Run LoRA at rank 8 on (a) query and value only, (b) all four attention projections, (c) the MLP's two layers only. You will need to extend `add_lora` for (c). Which placement gives the best accuracy per trainable parameter?

## 7. Too much of a good thing

Full fine-tune with learning rates of `1e-4`, `1e-3` and `1e-2` on 200 examples. Report task accuracy and story loss for each. Then do the same for LoRA. Which method is more sensitive?

## 8. Stretch: a real model

With the user's agreement to the downloads, fine-tune a small open model (under 1B parameters) with `peft` on 200 examples of a task you care about. Report base accuracy, base-plus-best-prompt accuracy and tuned accuracy on a held-out set. Project P08 does this offline on the course's own model first.
