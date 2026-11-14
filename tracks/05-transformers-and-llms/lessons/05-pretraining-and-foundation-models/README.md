# 5.5 Pretraining and foundation models

**Time:** about 3 hours. **Prerequisites:** 5.3. **Needs:** `uv sync --group dl` for the last experiment only.

**After this lesson you can:**

- Say what makes a model a foundation model
- Estimate the compute, time and cost of training a model from its size and data
- Describe the stages of a pretraining data pipeline and why each exists
- Explain scaling laws and what they predict

## Why it matters

You will almost certainly never pretrain a large model. You will, constantly, choose between models that someone else pretrained, read their model cards, and be asked why one costs ten times another or whether "we should train our own". Answering needs a working picture of what pretraining involves and what it costs.

That picture is mostly arithmetic. Lesson 5.3's training loop is the real one. What changes at scale is the size of three numbers, parameters, tokens and compute, and the amount of engineering needed to feed the loop with clean data.

## Concept

### What a foundation model is

A **foundation model** is a model trained once, on broad data, with a self-supervised objective, and then adapted to many tasks it was not specifically trained for.

Each part of that sentence matters:

- **Self-supervised.** The training signal comes from the data itself: predict the next token. No one labels anything, so the amount of usable data is enormous.
- **Broad data.** Web pages, books, code, scientific papers, conversations. Breadth is what makes the model general.
- **Adapted, not rebuilt.** By prompting, by fine-tuning (5.8), or by retrieval (Track 7). Before foundation models, each task had its own model trained from scratch on its own labelled data.

The surprising fact, and the reason the field changed, is that next-token prediction on enough text produces a model that can translate, summarize, write code and answer questions. Predicting the next token well requires modelling whatever produced the text: grammar, facts, reasoning steps, the style of an author.

### The stages of making a chat model

| Stage | Data | Objective | Result |
|---|---|---|---|
| **Pretraining** | Trillions of tokens of general text | Next-token prediction | A **base model**: continues any text |
| **Instruction tuning** (5.8) | Thousands to millions of prompt-response pairs | Next-token prediction on responses | Follows instructions, uses a chat format |
| **Preference tuning** (5.10) | Human or model judgements of outputs | Prefer better responses | Helpful, safe, well-behaved |

Pretraining takes nearly all of the compute. The later stages take a small fraction and determine most of how the model feels to use. A base model given "What is the capital of France?" may answer, or may continue with more quiz questions: it completes documents, it does not converse.

### Compute: the 6ND rule

Training a transformer costs about

```
FLOPs ≈ 6 × N × D
```

where `N` is the number of parameters and `D` the number of training tokens. A forward pass uses each weight once per token, a multiply and an add: 2 operations per parameter per token. The backward pass costs about twice that. Total 6. Inference is the forward pass only: `2 × N` per token.

Worked example, GPT-3: 175 billion parameters, 300 billion tokens.

```
6 × 175e9 × 300e9 = 3.15e23 FLOPs
```

The paper reports 3.14e23. The rule is that good.

To turn operations into time and money, divide by what a GPU delivers. A current data-centre GPU peaks near `1e15` operations a second in mixed precision, and real training jobs sustain perhaps 40% of the peak. So one GPU-hour is about `1.4e18` useful operations. These two figures are rough and change with every hardware generation; the method does not.

| Model | Parameters | Tokens | FLOPs | GPU-hours | Cost at $2.50 an hour |
|---|---|---|---|---|---|
| This course's GPT | 391 thousand | 4.1 million | 9.6e12 | 0.000007 | nothing |
| GPT-2 small | 124 million | 9 billion | 6.7e18 | 4.7 | $12 |
| GPT-3 | 175 billion | 300 billion | 3.2e23 | 219,000 | $550,000 |
| A 70-billion-parameter open model | 70 billion | 15 trillion | 6.3e24 | 4.4 million | $11 million |

Read the table as orders of magnitude, on today's hardware, for a single successful run. Real budgets are several times larger: failed runs, experiments, evaluation, data processing and staff. GPT-3 cost far more in 2020, when GPUs were slower. And 4.4 million GPU-hours means thousands of GPUs for months, which only a few organizations can arrange at any price.

### Scaling laws

Loss falls smoothly and predictably as parameters, data and compute grow: roughly a straight line on a log-log plot, over many orders of magnitude. This is what made it rational to spend millions on a training run. The result could be forecast from smaller runs.

Two consequences:

- **Diminishing returns.** Each constant improvement in loss needs a constant *multiple* of compute. Ten times the compute buys about the same step each time.
- **Balance.** For a fixed compute budget there is a best split between model size and data. The "Chinchilla" result put it near **20 tokens per parameter**. Too big a model on too little data wastes capacity; too small a model on abundant data cannot absorb it. Since `compute = 6ND`, the optimal model size grows with the square root of the budget: 100 times the compute calls for a model 10 times larger trained on 10 times the data.

GPT-3 was trained on 1.7 tokens per parameter, far below 20. By this analysis it was much too large for its data, and a smaller model trained longer would have matched it. Many current models go the other way, well past 20 tokens per parameter, because a smaller model that costs more to train is cheaper to *serve*, and serving is where most of the money goes.

### Data

At this scale, data work is most of the engineering. A typical pipeline:

1. **Collect.** Web crawls, licensed books and articles, code repositories, synthetic data.
2. **Extract.** Strip markup, navigation and boilerplate to get the text.
3. **Filter for quality.** Drop pages that are too short, mostly symbols, repetitive, machine-generated spam, or in the wrong language. Often a small classifier does this.
4. **Deduplicate.** The web is full of copies. Exact duplicates are found by hashing. Near-duplicates (the same article with a different footer) are found by comparing sets of word n-grams, with MinHash to make it scale.
5. **Filter for safety and legality.** Remove personal data, toxic content, and material that licences or policy exclude.
6. **Tokenize and shard.** Write token IDs to files that training reads in a shuffled stream.

Why deduplication matters so much: a passage that appears a thousand times is memorized verbatim, which wastes capacity and creates privacy and copyright problems. Duplicates between training and evaluation data also make test scores meaningless (lesson 5.12).

### What changes in the training loop at scale

Nothing fundamental. The additions are engineering:

- **Mixed precision**: 16-bit floats for most of the work, half the memory and faster.
- **Gradient accumulation and huge batches**, spread over many GPUs.
- **Distributed training**: copies of the model on many machines exchange gradients; very large models are also split across machines.
- **Checkpointing and restarts.** Runs last weeks. Hardware fails daily.
- **Monitoring.** Loss curves, gradient norms, and periodic evaluations, watched for the instabilities of lesson 4.6.

## Build it from scratch

[pretraining.py](pretraining.py) has three parts.

**The calculators** are one line each:

```python
def training_flops(parameters, tokens):
    return 6 * parameters * tokens

def gpu_hours(flops, gpu_flops_per_second=1e15, utilization=0.4):
    return flops / (gpu_flops_per_second * utilization) / 3600
```

**The data pipeline** runs the cheap checks first, so the expensive comparison sees fewer documents:

```python
problem = quality_problem(document)             # too short, mostly symbols, repetitive
...
if fingerprint(document) in seen:               # exact duplicate, after normalizing case and spacing
...
if any(jaccard(mine, other) >= 0.8 for other in kept_shingles):     # near duplicate
```

On seven sample documents it keeps two, and reports why each of the others was dropped. Always report the reasons: a filter that silently removes 40% of a corpus is a bug you will not notice.

**The data-scaling experiment** trains lesson 5.3's model for the same 1,200 steps on increasing amounts of the story corpus:

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/05-pretraining-and-foundation-models/pretraining.py
```

```
   stories   tokens  train loss  val loss
        50    2,421       0.061     1.680
       150    7,323       0.089     1.303
       500   24,270       0.292     0.656
     1,800   87,313       0.466     0.477
```

With 50 stories the training loss is 0.06 and the validation loss is 1.68. The model has memorized its training set and learned little that transfers. As data grows the training loss *rises*, because the model can no longer memorize, and the validation loss falls until the two meet. Same model, same compute: only the data changed. A model with 391,008 parameters given 2,421 tokens has 0.006 tokens per parameter. Given 87,313 it has 0.22, still far below 20, which is why even the last row would improve with more stories.

## In production

- **Almost nobody pretrains.** The decision you will face is which pretrained model to use and how to adapt it. "Should we train our own?" is nearly always answered by the table above.
- **Reading a model card.** Look for parameter count, context length, training-data cutoff date, licence, intended uses and evaluation results. The cutoff date tells you what the model cannot know without retrieval.
- **Continued pretraining** on your own domain's text is a real, affordable option: start from an open model and train further on, say, legal or clinical text. It costs a tiny fraction of pretraining.
- **Open datasets and tools.** Common Crawl is the raw web; curated sets such as FineWeb are built from it with pipelines like this lesson's. Hugging Face `datasets` streams them.
- **Data provenance is a legal question** as well as a technical one. Licences, copyright and privacy law apply to training data. Involve the people responsible early.
- **Serving cost dominates.** A widely used model costs more to run than it did to train. This pushes providers toward smaller, longer-trained models and toward the inference work of Track 9.

## Pitfalls

- **Quoting training cost as GPU price times hours for one run.** The real figure includes everything that did not work.
- **Assuming more parameters is better.** For a fixed budget, an oversized model is undertrained.
- **Skipping deduplication.** It inflates the corpus, causes memorization and contaminates evaluation.
- **Filters that drop data silently.** Count what each rule removes and look at samples.
- **Treating a base model like a chat model**, or the reverse. They are prompted differently.
- **Forgetting the cutoff.** A model knows nothing after its training data ends, and often does not know that.

## Exercises

See [exercises.md](exercises.md). Solutions: [pretraining_solutions.py](pretraining_solutions.py).

## Quiz

1. What three things make a model a foundation model?
2. Where does the 6 in `6ND` come from?
3. Compute grows 100 times. By the Chinchilla rule, how should model size and data change?
4. Why remove near-duplicate documents?
5. In the data-scaling table, why does training loss rise as data is added?
6. What is the difference between a base model and a chat model?

<details>
<summary>Answers</summary>

1. Self-supervised training, on broad data, followed by adaptation to many tasks.
2. About 2 operations per parameter per token for the forward pass and about 4 for the backward pass.
3. Both grow about 10 times, since compute is proportional to their product and they should stay in proportion.
4. They are memorized instead of generalized from, they waste compute, and copies shared between training and test data invalidate evaluation.
5. With little data the model memorizes it. With more it cannot, so its training loss approaches the true difficulty of the text while its validation loss improves.
6. A base model only continues text. A chat model has been further tuned to follow instructions in a conversation format and to prefer helpful responses.

</details>

## Interview questions

1. **Estimate the cost of training a 7-billion-parameter model on 2 trillion tokens.** `6 × 7e9 × 2e12 = 8.4e22` FLOPs; at about `1.4e18` useful operations per GPU-hour, roughly 58,000 GPU-hours, on the order of $150,000 for one run; state the assumptions.
2. **What are scaling laws and why did they matter?** Predictable power-law improvement of loss with parameters, data and compute; they let organizations forecast the return on very large runs.
3. **What is in a pretraining data pipeline?** Collection, text extraction, quality filtering, exact and near deduplication, safety and licence filtering, tokenization and sharding; with counts reported at each step.
4. **Why does next-token prediction produce general capabilities?** Predicting text well requires modelling the processes that generate it; the objective needs no labels, so it can use nearly all written text.
5. **Why might a provider train a smaller model for longer than is compute-optimal?** Inference cost scales with parameters and dominates lifetime cost.
6. **A stakeholder wants to pretrain a company model from scratch. What do you say?** Compare the cost and data requirement with fine-tuning or continued pretraining of an open model and with retrieval; from-scratch is rarely justified.
