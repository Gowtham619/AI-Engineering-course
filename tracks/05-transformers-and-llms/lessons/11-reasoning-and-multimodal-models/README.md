# 5.11 Reasoning and multimodal models

**Time:** about 3 hours. **Prerequisites:** 5.3, 5.4, 5.6. **Needs:** `uv sync --group dl` for the two training experiments.

**After this lesson you can:**

- Explain why generating intermediate steps lets a model solve problems it cannot solve directly
- Decide when extended reasoning is worth its cost and latency
- Explain how an image becomes tokens and estimate how many
- Design an application around reasoning and vision inputs

## Why it matters

Two capabilities changed what applications can do. **Reasoning models** work through a problem in generated text before answering, and solve tasks that the same model answering immediately gets wrong. **Multimodal models** accept images, and often audio and video, alongside text.

Both are easy to use and easy to misuse. Reasoning multiplies cost and latency, so turning it on everywhere is waste and leaving it off everywhere loses accuracy on the hard requests. Images are converted to tokens, often thousands each, and a pipeline that ignores this runs out of context or budget. This lesson shows the mechanism of each on models small enough to train in seconds.

## Concept

### Why a model needs room to think

A transformer's forward pass has a fixed number of layers. Whatever it computes for the next token must fit in that fixed depth. Some answers need more sequential steps than there are layers.

A model that generates text has a way round this. Every token it writes is fed back in as input. If it writes down an intermediate result, the next forward pass starts from that result instead of from nothing. **The generated text is working memory, and each token is one more step of computation.**

That is the whole idea behind "chain of thought", "scratchpads" and reasoning models. The experiment below shows it in the starkest form: a task where a model scores 50% answering directly and 100% when it writes its steps.

### From a prompt trick to a model feature

- **Chain-of-thought prompting.** Add "think step by step", or show worked examples. The model writes reasoning, then the answer. It works with any model.
- **Reasoning models.** The model is trained to produce a reasoning section before its answer, often long, usually separated from the final response. An API setting controls how much it may think: a budget of tokens, or an effort level.

What to know about the reasoning section:

- **It is output.** Thinking tokens are generated one at a time and billed as output tokens. Eight thousand thinking tokens before a 500-token answer make the request about ten times more expensive and much slower.
- **It uses the context window.** Thinking counts against the output limit.
- **It may be summarized or hidden.** Some providers return a summary instead of the raw reasoning.
- **It is not a guaranteed account of how the answer was produced.** Models can state reasoning that is not what drove the answer. Treat it as useful evidence for debugging, not as proof.

### When reasoning helps

| Helps | Does little |
|---|---|
| Multi-step maths and logic | Lookup and simple extraction |
| Planning, and choosing between tools | Classification with clear criteria |
| Debugging and non-trivial code changes | Reformatting, translation of short text |
| Problems with constraints to satisfy together | Tasks limited by missing information |

Reasoning does not add knowledge. If the model lacks a fact, thinking longer produces a more elaborate wrong answer. Use retrieval for that.

A practical pattern is the one from lesson 5.7: route. Easy requests go to a fast model with no extended reasoning; hard ones get a reasoning model and a larger budget.

### Self-consistency: think several times and vote

Sample several answers at a temperature above zero and take the most common. If each sample is right with probability `p > 0.5`, the majority is right more often than any one sample:

| p | 1 sample | 3 | 5 | 11 | 25 |
|---|---|---|---|---|---|
| 0.4 | 0.400 | 0.352 | 0.317 | 0.247 | 0.154 |
| 0.6 | 0.600 | 0.648 | 0.683 | 0.753 | 0.846 |
| 0.8 | 0.800 | 0.896 | 0.942 | 0.988 | 1.000 |

Two things to notice. Voting amplifies whatever is more likely: below 0.5 it makes things *worse*, if wrong samples agree with each other. And the cost is linear in the number of samples while the gain shrinks.

The share of samples that agree is also a confidence signal. Five identical answers and five different answers tell you different things.

### How an image becomes tokens

A transformer takes a sequence of vectors. Text gets there through a tokenizer and an embedding table. An image gets there like this:

1. **Cut the image into patches**, a grid of small squares, commonly 14 or 16 pixels on a side.
2. **Flatten each patch** into a vector of its pixel values. A 16 × 16 colour patch is `16 × 16 × 3 = 768` numbers.
3. **Project each vector** with a linear layer to the model's width. This is the image's "embedding table".
4. **Add position information**, so the model knows where each patch was.
5. **Run transformer blocks** over the sequence of patch vectors.

That is a **vision transformer** (ViT). Each patch is a token. A 224 × 224 image at 16-pixel patches is `14 × 14 = 196` tokens.

In a multimodal language model, an image encoder of this kind turns the image into a sequence of vectors, a small adapter maps them into the language model's embedding space, and they are placed in the sequence alongside the text tokens. From there on the language model treats them like any other tokens: text can attend to image patches and the answer is generated as usual.

### Image token arithmetic

The number of tokens grows with the image's *area*:

```
tokens ≈ (width / patch) × (height / patch)
```

| Image | Tokens at 14-pixel patches |
|---|---|
| 224 × 224 | 256 |
| 1024 × 1024 | 5,476 |
| 4032 × 3024, a phone photo | 62,208 |
| the same, resized to 1568 on its long side | 9,408 |

Providers therefore resize large images, and each documents its own rule and its own tokens-per-image formula. Many also merge neighbouring patches to cut the count further. The principles hold everywhere: bigger images cost more, cost grows with area, and detail smaller than a patch after resizing is lost. If a model misreads small print in a screenshot, crop to the region that matters before reaching for a bigger model.

### What multimodal models are good and bad at

Good: describing scenes, reading documents and charts, extracting fields from forms, understanding screenshots and UI, comparing images. Weaker: precise counting of many objects, exact spatial measurement, very small text, and fine detail in large images after resizing. As with text, check on your own data.

## Build it from scratch

[reasoning_and_vision.py](reasoning_and_vision.py):

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/11-reasoning-and-multimodal-models/reasoning_and_vision.py
```

### A scratchpad makes a task learnable

The task is the parity of 10 bits: is the number of ones odd or even? Flipping any single bit flips the answer, so there are no shortcuts. Two versions of the training data:

```
direct:      1 0 1 1 0 0 1 0 1 1 = 0
scratchpad:  1 0 1 1 0 0 1 0 1 1 : 1 1 0 1 1 1 0 0 1 0 = 0
```

In the scratchpad version the model first writes the running parity after each bit. Each step is trivial: look at the previous step and one input bit. The same two-layer GPT is trained on both, on 716 of the 1,024 possible strings, and tested on the 308 it has never seen.

```
parity of 10 bits, tested on bit strings never seen in training:
  answer directly                  accuracy 50.3%, 3 generated tokens per answer
  write the running parity first   accuracy 100.0%, 14 generated tokens per answer
```

Answering directly, the model is at chance. It cannot compute a ten-step chain in two layers, and memorizing the training strings does not transfer. With the scratchpad it is perfect on unseen inputs, because it learned the *procedure*. The price is on the right: more than four times as many generated tokens. That trade, accuracy for tokens, is extended reasoning in miniature.

The solutions add a look at an undertrained scratchpad model: accuracy 48%, all ten steps right on only 13% of strings, and the final answer equal to the last step it wrote **100%** of the time. The model follows its own reasoning faithfully, including when the reasoning is wrong. One early slip propagates to the end. Long chains of reasoning are only as reliable as every step in them.

### A vision transformer in miniature

`patchify` cuts images into tiles and flattens each. For a 4 × 4 image with 2 × 2 patches:

```python
patchify(image, 2)[0]
# [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]      four patches, four pixels each
```

The model is a linear layer on each patch, a learned position per patch, two bidirectional transformer blocks (lesson 5.4), an average, and a classifier. Trained on scikit-learn's 8 × 8 digits for 400 steps:

```
  patch 4 x 4:  4 tokens per image, test accuracy 97.5%
  patch 2 x 2: 16 tokens per image, test accuracy 93.5%
  patch 1 x 1: 64 tokens per image, test accuracy 91.4%
  patch 2 x 2 without position embeddings: test accuracy 68.5%
```

Two findings:

- **Position information is essential.** Without it accuracy falls from 93.5% to 68.5%. The model sees a bag of patches and cannot tell a 6 from a 9.
- **More tokens were not better here.** Smaller patches give the model finer detail and a harder learning problem: with single pixels as tokens, it must discover from scratch that neighbouring pixels belong together. With the same short training, the coarsest patches won. With far more data and training the ordering reverses, which is why real vision transformers need large datasets. It is a reminder that "more resolution" is not automatically "more accuracy".

## In production

- **Control the thinking.** Use the provider's budget or effort setting. Start low, raise it for request types where evaluation shows a gain. Check current documentation: parameter names and defaults differ by provider and model, and some sampling settings are restricted when reasoning is on.
- **Budget for it.** Set `max_tokens` high enough to cover thinking plus the answer, or the answer is cut off. Expect time-to-first-visible-token to be much longer; stream, and show progress.
- **Do not add "think step by step" to a reasoning model.** It already does. Describe the goal and constraints and let it work. Prompting advice for older models can make reasoning models worse.
- **Log thinking for debugging**, where it is available, and do not show it to end users as an authoritative explanation.
- **Images.** Resize before sending, crop to the relevant region, and send the smallest image that preserves the detail you need. For documents, check whether text extraction would do: text is far cheaper than pixels.
- **PDFs and scanned documents.** Many APIs accept PDFs and process each page as text plus an image. Token counts per page are substantial; count them.
- **Evaluate vision on your own images.** Lighting, resolution, handwriting and layout vary far more than text does.
- **Safety.** Text inside an image is input like any other. An instruction hidden in a screenshot is a prompt injection (Track 13).

## Pitfalls

- **Reasoning on everything.** Ten times the cost for no gain on simple tasks.
- **Expecting reasoning to supply missing facts.**
- **Truncated answers** because the output limit was consumed by thinking.
- **Trusting stated reasoning as a faithful trace.**
- **Voting when the model is usually wrong.** It makes the wrong answer more certain.
- **Sending full-resolution photos** and paying for tens of thousands of tokens, or having them silently downscaled until the text is unreadable.
- **Assuming exact counts and measurements from images** without checking.

## Exercises

See [exercises.md](exercises.md). Solutions: [reasoning_and_vision_solutions.py](reasoning_and_vision_solutions.py).

## Quiz

1. Why can writing intermediate steps let a model solve a problem it otherwise cannot?
2. How are thinking tokens billed, and what limit do they count against?
3. When does majority voting over samples hurt?
4. List the steps that turn an image into transformer inputs.
5. An image is doubled in width and height. What happens to its token count?
6. In the digit experiment, what happened without position embeddings, and why?

<details>
<summary>Answers</summary>

1. A forward pass has fixed depth. Written steps are fed back as input, so each generated token extends the computation and stores intermediate results.
2. As output tokens, against the output and context limits.
3. When each sample is right less than half the time and wrong samples tend to agree.
4. Cut into patches, flatten each, project linearly to the model width, add position information, run transformer blocks.
5. It roughly quadruples: tokens scale with area.
6. Accuracy fell from 93.5% to 68.5%. Without positions the model receives an unordered set of patches and loses the layout.

</details>

## Interview questions

1. **What is chain-of-thought and why does it work?** Generating intermediate reasoning before the answer; it gives a fixed-depth model additional serial computation and working memory through its own output.
2. **When would you enable extended reasoning in a product?** For multi-step, constraint-heavy or planning tasks where evaluation shows an accuracy gain worth the added cost and latency; routed, not universal.
3. **How do multimodal models process images?** A vision encoder splits the image into patches, embeds them, and an adapter maps them into the language model's token space, where they are attended to like text tokens.
4. **A user uploads a 12-megapixel photo of a receipt and the model misreads the total. What do you try?** Check the provider's resizing; crop to the receipt; raise effective resolution on the region of interest; consider OCR or text extraction; validate the number against line items.
5. **What is self-consistency, and what does it cost?** Sampling several answers and taking the majority; improves accuracy when single-sample accuracy is above one half, at a cost linear in the number of samples, and gives an agreement-based confidence.
6. **Can you trust a model's stated reasoning?** As a debugging aid, yes; as a faithful explanation, not necessarily. Verify conclusions independently.
