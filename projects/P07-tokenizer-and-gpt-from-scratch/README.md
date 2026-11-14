# P07 Tokenizer and GPT from scratch

**Track:** 5. **Time:** 15-20 hours. **Prerequisites:** lessons 5.1, 5.2, 5.3. **Needs:** `uv sync --group dl`.

## What you build

A complete small language model in one file that you wrote: a byte-pair-encoding tokenizer, a decoder-only transformer, a training loop, a checkpoint format and a command line.

```
$ uv run --group dl python p07_gpt.py train --steps 2000 --out gpt.pt
87,616 training tokens, vocabulary 512, 391,008 parameters
loss before training: 6.273 (ln 512 = 6.238)
step   250  train 1.634  val 0.606
...
step  2000  train 0.492  val 0.495
best validation loss 0.495 at step 2000, perplexity 1.64
behaviour over 100 generated stories: name 100%, pronoun 100%, object 68%, complete 100%

$ uv run --group dl python p07_gpt.py generate --checkpoint gpt.pt --prompt "once there was a"
once there was a bear named ben who lived in a garden. while walking he found a tiny kite in the grass. ...
```

The lessons built these parts with you and kept them in the course's shared package. Here you write them again, alone, without importing them. That is the point. Being able to produce a working transformer from an empty file, and to debug it when the loss does not move, is the difference between having read about these models and understanding them. It is also a common interview exercise.

## The one rule

Do not import `aicourse.bpe` or `aicourse.tinygpt`. You may import the corpus, `aicourse.tinytext`, and you may look at the lessons while you work. Use `nn.Linear`, `nn.Embedding` and `nn.LayerNorm`; write the attention yourself, with an explicit mask.

## The data

The generated story corpus from lesson 5.3: 2,000 short stories, 1,800 for training and 200 for validation, split on story boundaries. The starter's `load_corpus` ends every story with the special token `<|endoftext|>`, as real training data does. No download.

## Requirements

### Tokenizer

1. Byte-level BPE: train, encode, decode. Decoding an encoding returns the original text exactly, for any Unicode string.
2. Training is **deterministic**: the same text gives the same merges.
3. A **special token**, `<|endoftext|>`, that is one ID, counts towards the vocabulary size and never takes part in a merge.
4. `encode(text, allow_special=False)` treats special-token text as ordinary characters. This is what you would use on text a user typed.

### Model

5. Token and position embeddings, pre-norm blocks, a final norm, and an output layer **tied** to the token embedding.
6. Causal attention written out: scores, mask, softmax, weighted sum.
7. `generate` with temperature, top-k, a stop token and a seed. It must work when the text grows past the context length.

### Training

8. AdamW, warm-up then cosine decay, gradient clipping.
9. Evaluate on the validation set at intervals, on the same batches every time so that numbers are comparable.
10. Keep a **checkpoint of the best validation loss**: one file containing the configuration, the weights, the tokenizer and the history. Loading it must reproduce the validation loss exactly.

### Evaluation

11. Report validation loss and perplexity.
12. Report **behaviour**: over 100 generated stories, how often the story keeps one name, uses the matching pronoun, keeps one object, and ends properly.

### Tests

13. Offline, well under a minute: tokenizer round trips and the lesson's worked example, special-token handling, model shapes, the starting loss, causality, weight tying, reproducible generation, that training lowers the loss, and that a checkpoint restores everything.

## Getting started

Copy [starter/p07_gpt_starter.py](starter/p07_gpt_starter.py) into your repository as `p07_gpt.py`.

Suggested order, each step verified before the next:

1. The tokenizer, without special tokens. Test it on `aaabdaaabac` from lesson 5.1: the first three merges are `aa`, `ab`, `aaab`.
2. Special tokens. Check that no learned token contains part of `<|endoftext|>`.
3. The model's forward pass. Check the output shape, then that the loss on random targets is close to `ln(vocab_size)`.
4. The causality test: change a late token and confirm that earlier outputs do not move. Write this before you train anything.
5. **Overfit one batch.** If four sequences cannot be memorized, stop and debug.
6. The full training loop on a small configuration, then the real one.
7. Generation, then the behaviour checks.
8. Checkpointing and the command line.

Questions to answer in your README:

- What was your loss before training, and how close was it to `ln(vocab_size)`?
- At which step did each behaviour (name, pronoun, object) become reliable? Did the loss show it?
- What is the smallest model that still gets all four behaviours above 95%?
- Which bug cost you the most time, and which test would have caught it sooner?

## Done when

- Validation loss is in the reference range below.
- Name and pronoun consistency are at least 95% and you report the object rate honestly.
- A saved checkpoint, loaded in a fresh process, generates stories from the command line.
- Tests pass offline.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Tokenizer | Round trips, deterministic, special token | Untrusted-input mode; trained in under a second |
| Model | Correct shapes, causal, tied weights | Attention written out and verified against `F.scaled_dot_product_attention` |
| Training | Loss in the reference range | Learning curves plotted; a size or step ablation |
| Checkpointing | One file restores the model and tokenizer | Exact validation loss after reload, proven by a test |
| Evaluation | Loss and perplexity | Behaviour rates tracked through training |
| Tests | Offline and fast | Causality and overfit-one-batch tests written before training |

## Stretch goals

- **A KV cache.** Cache each layer's keys and values so that generating a token computes only the new position. Verify the output is identical and measure the speed-up. Track 9 returns to this.
- **Rotary positions** in place of learned position embeddings (lesson 5.2), then generate past the training context and compare.
- **Real text.** Train on a public-domain book or the TinyStories dataset. You will need a larger vocabulary, a larger model and a GPU.
- **Top-p sampling** and a repetition penalty (lesson 5.6).
- **Load GPT-2.** Write a loader that maps the published GPT-2 small weights onto your model class and generate from it. If your architecture is right, it works.

## Reference solution

[solution/p07_gpt.py](solution/p07_gpt.py), tested by [solution/test_p07_gpt.py](solution/test_p07_gpt.py). Open it after yours meets the bar.

Measured on a laptop CPU, 3 layers, width 96, context 64, vocabulary 512, 391,008 parameters, dropout 0.1:

| Steps | Time | Validation loss | Name | Pronoun | Object | Complete |
|---|---|---|---|---|---|---|
| 2,000 | about 85 s | 0.495 | 100% | 100% | 68% | 100% |
| 3,000 | about 2 min | 0.479 | 100% | 100% | 100% | 100% |

**Reference range:** a validation loss between 0.45 and 0.52 after 2,000 to 3,000 steps. Above 0.6 at that point, something is wrong.

Two notes on those numbers. The lesson's model reached 100% on the object rule by step 1,500; this one, with dropout of 0.1, is slower to get there. Dropout protects against overfitting later at the price of slower learning now, and on a run this short the price shows. And the object rule is the last thing learned in both, with almost no visible change in the loss, which is the lesson's main finding again: measure behaviour, not only loss.
