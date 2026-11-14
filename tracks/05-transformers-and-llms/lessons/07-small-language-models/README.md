# 5.7 Small language models

**Time:** about 3 hours. **Prerequisites:** 5.5, 5.6. **Needs:** `uv sync --group dl` for the cascade experiment.

**After this lesson you can:**

- Say what a small language model is and what it is good at
- Work out whether a model fits on a device and roughly how fast it will run
- Compare the cost of an API with the cost of hosting a small model
- Design a cascade or router that sends each request to the cheapest model that can handle it

## Why it matters

The biggest model is rarely the right model for every request. A **small language model** (SLM), roughly 1 to 10 billion parameters, runs on a laptop, a phone or one modest GPU. It answers in a fraction of the time, costs a fraction as much, and can run where data must not leave the building or where there is no network at all.

Most production systems end up using several models: a small one for the simple, frequent requests and a large one for the hard ones. Deciding which request goes where, and proving that quality holds, is ordinary AI engineering work. This lesson gives you the arithmetic and a measured example.

## Concept

### What counts as small

There is no official line. A working one:

| Class | Parameters | Runs on | Examples |
|---|---|---|---|
| Tiny | under 1B | Phones, browsers, microcontrollers with effort | SmolLM, Gemma 270M |
| Small | 1B to 10B | Laptops, phones (low end of range), one consumer GPU | Phi, Gemma, Llama 3B and 8B, Qwen small, Mistral 7B |
| Medium | 10B to 100B | One or a few data-centre GPUs | Llama 70B, Qwen 32B and 72B |
| Frontier | undisclosed, larger | Provider's clusters, through an API | Claude, GPT, Gemini |

Names and sizes change every few months. The classes and the reasoning do not.

### Why small models became good

A 3-billion-parameter model today outperforms the 175-billion-parameter GPT-3 of 2020 on most tasks. Three reasons, all from earlier lessons:

- **More training per parameter.** Lesson 5.5: training far past the compute-optimal point makes a model of a given size better, and is worth it when the model will be served cheaply for years.
- **Distillation and synthetic data** (lesson 5.9): small models are trained on the outputs of large ones.
- **Better architectures and data.** The block refinements of lesson 5.2 and much cleaner training data.

### What small models are good and bad at

| Good | Weak |
|---|---|
| Classification, routing, tagging | Long multi-step reasoning |
| Extraction into a fixed schema | Broad or obscure world knowledge |
| Summarizing and rewriting short text | Long documents and long outputs |
| Simple, well-specified tool calls | Ambiguous instructions |
| Any narrow task after fine-tuning (5.8) | Many tools or complex agent loops |

The pattern: a small model does well when the task is **narrow and well specified** and the answer is **in the input**. It does badly when the task needs knowledge or reasoning the model has to supply itself. Fine-tuning moves a task from the right column to the left more often than you would expect.

### Will it fit?

Memory has two parts.

**Weights.** Parameters times bits per parameter:

```
8 billion parameters × 16 bits = 16 GB        × 4 bits = 4 GB
```

Models are trained at 16 bits. **Quantization** stores them at 8 or 4 bits with a small loss of quality (Track 9 covers how). Four bits is the common choice for local use, so a quick rule is **half a gigabyte per billion parameters**.

**The KV cache.** During generation the model keeps each layer's keys and values for every token in the context (Track 9). That is two tensors per layer of size `context × d_model`:

```
8B model: 32 layers, width 4096, context 8192, 16 bits
2 × 32 × 8192 × 4096 × 2 bytes = 4.3 GB
```

Long contexts cost real memory. Most current models share key-value heads between several query heads (grouped-query attention, lesson 5.2's exercise), which cuts this to a quarter or less.

Leave headroom: an operating system will not give one application all of a device's memory.

### How fast will it run?

To produce one token the model reads every weight once. On CPUs and laptops, generation speed is limited mostly by how fast memory can be read:

```
tokens per second ≈ memory bandwidth ÷ model size in bytes
```

A laptop with 100 GB/s of memory bandwidth running a 4 GB model: at most about 25 tokens a second. Quantizing from 16 to 4 bits makes the model four times smaller and so about four times faster. This is a ceiling for one stream; a GPU serving many requests at once is a different calculation (Track 9).

### What does it cost?

An API charges per token. A machine you run costs the same per hour whether it is busy or idle. So there is a break-even volume.

Take a request of 2,000 input and 300 output tokens at illustrative prices of $3 and $15 per million tokens: about one cent. A GPU at $1.20 an hour costs $876 a month. Break-even is about 83,000 requests a month, one every 30 seconds.

That comparison flatters self-hosting. It assumes the small model is good enough, the machine is used around the clock, one machine is enough for peak load and for redundancy, and nobody's time is spent running it. In practice self-hosting pays when volume is high and steady, or when the reason is not cost at all: privacy, latency, offline use or control.

Note that the comparison is usually not "large model by API against small model on my hardware". Providers sell small models by API too, at a small fraction of the price of their largest. Using a provider's small model is the easy first step.

### Using both: cascades and routers

**A cascade** sends every request to the small model first. If the small model is confident, its answer is used. Otherwise the request **escalates** to the large model. Every request pays for the small model; escalated ones pay for both.

**A router** decides before calling anything, from features of the request: its type, its length, a classifier's prediction of difficulty. Each request pays for one model.

Both rely on the same fact: most traffic is easy. If 70% of requests can be answered by a model that costs a tenth as much, the bill falls by more than half.

The confidence signal for a cascade can be the probability of the chosen answer (lesson 5.6's constrained choice), agreement between several samples, a self-check, or a validation rule such as "the output parses and passes the schema".

## Build it from scratch

[small_models.py](small_models.py) has the sizing and cost functions and a real cascade.

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/07-small-language-models/small_models.py
```

### Sizing

```
model     16-bit    4-bit  + 8k context   fits (4-bit, 8k context) and tokens a second
1B         2.4GB    0.6GB         1.0GB   phone 83/s, laptop 167/s, workstation GPU, 24 GB 1500/s
3B         6.4GB    1.6GB         2.5GB   phone 31/s, laptop 62/s, workstation GPU, 24 GB 562/s
8B        16.0GB    4.0GB         5.6GB   phone 12/s, laptop 25/s, workstation GPU, 24 GB 225/s
70B      140.0GB   35.0GB        44.4GB   none of these
```

The speeds are bandwidth ceilings, not benchmarks: real numbers are lower, and a phone will throttle when it gets hot. The shape is what matters. An 8B model at 4 bits is usable on a laptop. A 70B model needs data-centre hardware.

### The cascade experiment

Two real models from this track: a small one with 31,200 parameters and a large one with 391,008, about 13 times bigger. The task is 289 questions from held-out stories. Each is a story cut off just before the second mention of the character's name, or of the object, and the model must pick the right word from eight options. The small model's confidence is the probability it gives its choice.

```
small alone: 61.2%   large alone: 100.0%
  object questions (173): small 86% correct, mean confidence 0.77
  name questions (116): small 25% correct, mean confidence 0.26
  threshold  accuracy  escalated  cost vs large only
       0.00     61.2%       0.0%                0.08
       0.30     91.0%      39.1%                0.47
       0.50     99.0%      56.4%                0.64
       0.70    100.0%      57.8%                0.66
       0.90    100.0%      79.6%                0.88
       1.01    100.0%     100.0%                1.08
cheapest way to reach 98%: threshold 0.48, accuracy 98.3%, cost 0.63 of large-only
```

The small model is good at one kind of question and near chance on the other, and its confidence shows which is which. Read the table from the top:

- Threshold 0: the small model answers everything. Cheap, 61% right.
- Threshold 0.5: just over half the requests escalate. Accuracy is 99.0% at 64% of the cost of using the large model for everything.
- Threshold above 1: everything escalates. Accuracy is the large model's, and the cost is *higher* than large-only, 1.08, because the small model was paid for and never used.

The whole method depends on the small model **knowing when it does not know**. The solutions check this: where its confidence is between 0.7 and 1.0 it is right 100% of the time; where it is below 0.3 it is right 24% of the time. A model whose confidence carried no information would make the cascade useless.

Two more results from the solutions:

- **A router** that sends name questions to the large model and object questions to the small one costs 0.45 and scores 91.3%. It is cheaper than the cascade, because no request pays twice, and less accurate, because it cannot catch the object questions the small model gets wrong.
- **Choose the threshold on one set and report on another.** The threshold 0.48 was chosen to reach 98% on half the questions, where it scored 98.6%. On the other half it scored 97.2%. A number tuned and measured on the same data is optimistic.

## In production

- **Running small models locally.** Ollama and LM Studio for a quick start; llama.cpp underneath them, using 4-bit GGUF files; MLX on Apple hardware. For serving many users, vLLM or TGI on a GPU (Track 9).
- **Start with a provider's small model.** Same API as the large one, far cheaper and faster, no infrastructure. Move to self-hosting only for a reason.
- **Fine-tune for the narrow task** (5.8). A fine-tuned small model often matches a prompted large one on a specific job.
- **Evaluate on your task.** Public benchmark rankings say little about your tickets or your contracts. Build the eval first (5.12), then compare models on it.
- **Measure the cascade as a system.** Track the escalation rate, accuracy on escalated and non-escalated requests separately, and latency: an escalated request waits for both models.
- **Watch for drift.** If the mix of requests changes, the threshold that was right last quarter may not be.
- **On-device constraints** go beyond memory: battery, heat, download size, and the range of hardware your users own.

## Pitfalls

- **Choosing the largest model by default** for a task a small one does as well, at many times the cost and latency.
- **Assuming the small model is good enough** without an evaluation on your data.
- **Sizing by weights alone** and forgetting the KV cache at long context.
- **Comparing API price with GPU price** and ignoring utilization, redundancy and engineering time.
- **A cascade with an uncalibrated confidence signal.** Check that high confidence really means high accuracy before relying on it.
- **Tuning the threshold on the test set.**
- **Asking a small model to be an agent** with many tools and long plans. That is where small models fail most visibly.

## Exercises

See [exercises.md](exercises.md). Solutions: [small_models_solutions.py](small_models_solutions.py).

## Quiz

1. Roughly how much memory do an 8B model's weights need at 4 bits?
2. What else uses memory during generation, and what does it grow with?
3. Why does quantizing a model make it faster on a laptop?
4. What is the difference between a cascade and a router?
5. In the experiment, why does a threshold above 1 cost more than using only the large model?
6. What property must the small model have for a cascade to work?

<details>
<summary>Answers</summary>

1. About 4 GB: half a gigabyte per billion parameters.
2. The KV cache, which grows with context length, the number of layers and the width.
3. Speed is limited by reading the weights from memory for every token. Fewer bytes are read faster.
4. A cascade always tries the small model and escalates when it is unsure, so escalated requests pay twice. A router chooses one model before calling.
5. Every request still pays for the small model, whose answer is then discarded.
6. Its confidence must be informative: it must be right when confident and unsure when wrong.

</details>

## Interview questions

1. **When would you use a small model instead of a frontier model?** Narrow, well-specified tasks at high volume; strict latency; data that cannot leave a device or network; offline use; after fine-tuning.
2. **Will a 7B model run on a 16 GB laptop?** At 4 bits the weights are about 3.5 GB plus the KV cache and runtime, so yes; at 16 bits, 14 GB, effectively no. Expect roughly tens of tokens a second.
3. **Design a system that cuts model cost without losing quality.** Evaluate first; route or cascade easy requests to a small model with a validated confidence signal; measure escalation rate and accuracy on a held-out set; add caching and shorter prompts.
4. **How do you decide between a model API and self-hosting?** Volume and steadiness of load, privacy and residency requirements, latency, team capacity to operate it, and total cost including idle time and redundancy.
5. **What can serve as a confidence signal for escalation?** Token probabilities of a constrained answer, agreement among samples, schema or rule validation, a verifier model.
6. **Why are today's small models better than much larger old ones?** Longer training per parameter, distillation from large models, better data and architectures.
