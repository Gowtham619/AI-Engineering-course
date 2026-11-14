# 5.4 Encoders, decoders and model families

**Time:** about 3 hours. **Prerequisites:** 5.3. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Explain the difference between encoder-only, decoder-only and encoder-decoder transformers
- Describe masked-language modelling and how it differs from next-token prediction
- Pick the right family for a task: classification, embedding, generation, translation
- Explain why decoder-only models came to dominate

## Why it matters

"Transformer" names three related architectures. BERT, the model behind most embedding and reranking models you will use in Track 7, is an encoder. GPT, Claude, Llama and every chat model are decoders. T5 and the original translation transformer are encoder-decoders. They are built from the same block. The difference is one thing: which tokens each position is allowed to look at.

That one choice decides what a model is good for. A model that can read in both directions understands a passage better and cannot generate. A model that reads only leftward can generate anything and sees each token with half the context. Knowing which you are holding tells you what to use it for.

## Concept

### One switch: the attention mask

| Family | Each position attends to | Trained to | Good at |
|---|---|---|---|
| **Encoder-only** (BERT, RoBERTa, ModernBERT) | Every position, left and right | Fill in masked tokens | Classification, embeddings, reranking, extraction |
| **Decoder-only** (GPT, Claude, Llama, Mistral) | Itself and earlier positions | Predict the next token | Generation, and by prompting, almost everything |
| **Encoder-decoder** (T5, BART, the original transformer) | Encoder: everything. Decoder: its own past, plus the whole encoder output | Produce an output sequence from an input sequence | Translation, summarization, speech recognition |

As attention patterns, for a 3-token input and a 3-token output (row attends to column):

```
encoder          decoder          encoder-decoder (target rows; source | target)
1 1 1            1 0 0            1 1 1 | 1 0 0
1 1 1            1 1 0            1 1 1 | 1 1 0
1 1 1            1 1 1            1 1 1 | 1 1 1
```

In an encoder-decoder, the decoder's blocks have a third sublayer, **cross-attention**: the queries come from the decoder, the keys and values from the encoder's output. It is how the output reads the input.

### Masked-language modelling

An encoder cannot be trained to predict the next token: it can see the next token. BERT's objective instead hides some tokens and asks for them back.

```
input:   once there was a [MASK] named mia who lived in a [MASK] .
target:                    fox                           town
```

The loss is computed only at the hidden positions. BERT's recipe chooses 15% of positions and, of those, replaces 80% with `[MASK]`, 10% with a random token, and leaves 10% unchanged. The last two cases exist because `[MASK]` never appears when the model is used. If the model only ever had to work at `[MASK]` positions, it could ignore every real token's representation.

### What reading both ways buys

Take the sentence "once there was a fox named ___ who lived in a town. ... mia was very happy." The blank is answered later in the text.

- An encoder sees the later "mia" and can copy it.
- A decoder at the blank has seen only "once there was a fox named". It can only guess.

This lesson's experiment measures exactly that.

### What it costs

- **No generation.** An encoder gives you a vector per token. Producing text from it one masked token at a time is possible and poor.
- **Less training signal per sequence.** A decoder learns from every position: 64 predictions from a 64-token sequence. Masking at 15% gives about 10. The encoder needs more passes over the data to learn the same things.
- **Fixed-size inputs and outputs for classification.** To classify, you add a small layer on top of a pooled vector and fine-tune.

### Why decoder-only won

For several years the families were used side by side. Three things moved nearly everything to decoders:

1. **One interface for every task.** Classification, extraction, translation and summarization can all be written as "here is some text, continue it". One model, prompted differently, replaces many fine-tuned ones.
2. **Scaling.** Next-token prediction uses every token of every document as supervision and needs no labels. It kept improving as models and data grew.
3. **Simplicity.** One stack and one objective, and the KV cache (Track 9) makes generation efficient because earlier positions never change.

A decoder-only model handles an input-output task by putting the input in the prompt. The attention pattern is then the same as an encoder-decoder's, except that the "source" tokens also see only their own past.

### Where encoders still win

- **Embeddings and retrieval.** Most embedding models are encoders with a pooling step, trained contrastively (lesson 7.3). They are small, fast and cheap.
- **Rerankers.** A cross-encoder reads a query and a document together and outputs one relevance score.
- **High-volume classification.** A 100-million-parameter encoder classifying support tickets costs a small fraction of a call to a large chat model and answers in milliseconds.
- **Token-level tagging.** Named-entity recognition, redaction of personal data.

Encoder-decoders remain common where input and output are different kinds of things: speech to text (Whisper), and some translation systems.

### The families at a glance

| Model | Family | Typical size | You will meet it as |
|---|---|---|---|
| BERT, RoBERTa, DeBERTa, ModernBERT | Encoder | 100M to 400M | Classifiers, taggers |
| Sentence-transformer models, BGE, E5 | Encoder plus pooling | 30M to 600M | Embedding models (Track 7) |
| Cross-encoders | Encoder | 100M to 600M | Rerankers (Track 7) |
| T5, BART | Encoder-decoder | 60M to 11B | Summarization, translation |
| Whisper | Encoder-decoder | 40M to 1.5B | Speech recognition |
| GPT, Claude, Gemini, Llama, Mistral, Qwen | Decoder | 1B to hundreds of billions | Chat and agents |

## Build it from scratch

[model_families.py](model_families.py) builds an encoder from lesson 5.3's parts and compares it with the GPT.

The architectural change is one argument:

```python
mixed = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)      # the only difference
```

The corruption function:

```python
chosen = torch.rand(tokens.shape, generator=generator) < rate
roll = torch.rand(tokens.shape, generator=generator)
corrupted = tokens.clone()
corrupted[chosen & (roll < 0.8)] = mask_id                 # 80%: [MASK]
swap = chosen & (roll >= 0.8) & (roll < 0.9)               # 10%: a random token
corrupted[swap] = random_tokens[swap]                      # the remaining 10% stay as they are
```

And the loss, which indexes with the boolean map so that only chosen positions count:

```python
loss = F.cross_entropy(model(corrupted)[chosen], tokens[chosen])
```

### The experiment

Both models have the same size and train on the same stories. Then, on 200 held-out stories, the first mention of the character's name is hidden and each model is asked for it.

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/04-encoders-decoders-and-model-families/model_families.py
```

```
fill in the first mention of the name (200 held-out stories):
                                encoder  decoder
  all stories                       67%      13%
  name repeated later (167)         75%      11%
  name never repeated (33)          24%      22%
```

Read the rows:

- **The decoder scores 13%.** There are eight names; one in eight is 12.5%. It is guessing, because nothing to the left of the blank says which name it is. This is not a weakness of training. The information is not available to it.
- **The encoder scores 75% when the name appears again later.** It reads ahead and copies.
- **When the name is never repeated, the encoder falls to 24%.** That is not chance either. The story still contains "he" or "she", which narrows eight names to four, and one in four is 25%. The encoder is using the pronoun.

### An honest note about training

The first version of this experiment used BERT's 15% masking and the GPT's learning rate, for 2,000 steps. The encoder scored 20%: it had not learned to copy the name at all, although its loss looked reasonable. The decoder in lesson 5.3 learned the equivalent skill in 1,000 steps.

The cause is the training signal. With 15% masking, about 10 positions per sequence are scored, against 64 for the decoder. The name is one of them only occasionally. Raising the mask rate to 30% and lowering the learning rate to 0.001 got the encoder to the result above in 3,000 steps. It is the same lesson as 5.3's from another direction: the loss looked fine while a specific ability was missing, and only a targeted test showed it. It is also why later encoder recipes changed the objective: ELECTRA, for example, trains on every position.

## In production

- **You will fine-tune encoders and prompt decoders.** A typical encoder workflow is `AutoModelForSequenceClassification.from_pretrained("...")` in Hugging Face `transformers` and a few epochs on a few thousand labelled examples.
- **Use an encoder when the task is narrow, the volume is high and you have labels.** Use a chat model when the task is varied, labels are scarce or you need generated text. Lesson 5.7 works through the costs.
- **A common pattern is a cascade:** a small encoder handles the easy majority and passes uncertain cases to a large model.
- **Encoders have short contexts.** Classic BERT takes 512 tokens. Newer encoders take 8,000 or more. Check before you send long documents; most libraries truncate silently.
- **Embedding models are not interchangeable with chat models.** Different weights, different endpoints, different pricing. Track 7 covers them.

## Pitfalls

- **Asking an encoder to generate**, or using a chat model's hidden state as an embedding without checking it was trained for that.
- **Silent truncation** at an encoder's context limit.
- **Judging a masked-language model by its loss alone.** See the note above.
- **Forgetting `[MASK]` is a training-time token.** Fine-tuning and inference inputs do not contain it.
- **Reaching for a large chat model** for a high-volume classification that a small encoder would do faster, cheaper and more consistently.
- **Assuming "encoder" means old.** Retrieval, reranking and guardrail classifiers in current systems are encoders.

## Exercises

See [exercises.md](exercises.md). Solutions: [model_families_solutions.py](model_families_solutions.py).

## Quiz

1. What single thing distinguishes an encoder from a decoder?
2. What is masked-language modelling?
3. Why are some chosen tokens left unchanged or replaced by random tokens instead of `[MASK]`?
4. What is cross-attention?
5. Give two reasons decoder-only models became dominant.
6. Name two jobs for which you would still choose an encoder.

<details>
<summary>Answers</summary>

1. The attention mask: an encoder's positions see the whole sequence, a decoder's see only themselves and earlier positions.
2. Hide a fraction of the tokens and train the model to predict them from the rest, with the loss only at the hidden positions.
3. `[MASK]` never appears in real use, so the model must also keep good representations of ordinary tokens.
4. Attention in which the queries come from the decoder and the keys and values from the encoder's output; it is how the output reads the input.
5. Any task can be phrased as continuing text, so one model serves all of them; and next-token prediction learns from every token of unlabelled text and scaled well.
6. Embeddings for retrieval, reranking, high-volume classification, token tagging.

</details>

## Interview questions

1. **Compare BERT and GPT.** Same block; bidirectional attention with masked-token training versus causal attention with next-token training; understanding tasks versus generation.
2. **Why can't BERT generate text well?** It was trained to fill in isolated blanks given both sides, not to produce a sequence left to right; it has no consistent way to extend text.
3. **When would you choose a fine-tuned encoder over a prompted large model?** Narrow task, labelled data, high volume, strict latency or cost limits, need for consistent outputs.
4. **How does a decoder-only model do translation without an encoder?** The source is placed in the prompt; causal attention over the prompt plays the role of cross-attention.
5. **Why is masked-language modelling less sample-efficient than next-token prediction?** Only the masked fraction of positions contributes to the loss on each pass.
6. **What is an encoder-decoder still used for?** Sequence-to-sequence tasks with different input and output kinds, such as speech recognition.
