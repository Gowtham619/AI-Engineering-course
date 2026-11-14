# Exercises: 5.4 Encoders, decoders and model families

Solutions are in [model_families_solutions.py](model_families_solutions.py).

## 0. By hand

1. A 512-token sequence is masked at 15%. How many positions contribute to the loss? How many of those show `[MASK]`?
2. For each task, name the family you would start with: (a) tagging every word of a contract as a name, date or other; (b) writing a reply to a customer; (c) scoring how relevant 100 passages are to a query; (d) transcribing audio; (e) sorting 5 million support tickets a day into 20 categories.
3. In this lesson's experiment the decoder scored 13% and the encoder scored 24% on stories where the name is not repeated. Explain both numbers.

<details>
<summary>Answers</summary>

1. About 77 positions; about 61 of them (80%) show `[MASK]`.
2. (a) Encoder. (b) Decoder. (c) Encoder, as a cross-encoder reranker. (d) Encoder-decoder. (e) A fine-tuned encoder: the volume makes a large chat model slow and expensive.
3. The decoder has no information about the name and picks one of eight: 12.5%. The encoder can still see the pronoun, which leaves four names: 25%.

</details>

## 1. The three patterns

Write `attention_pattern(family, source, target)` returning a boolean matrix of who attends to whom, for `"encoder"`, `"decoder"` and `"encoder-decoder"`. For the last, return the target rows only, with the source columns first.

## 2. Sentence embeddings

Write `embed(encoder, tokenizer, texts)` that mean-pools the encoder's token vectors into one vector per text. Why mean-pool instead of taking the last token's vector, as you might with a decoder?

<details>
<summary>Answer</summary>

In an encoder every position has seen the whole text, so no position is special, and the average uses all of them. In a decoder only the last position has seen everything, so it is the natural summary. BERT-style models also offer a dedicated first token, `[CLS]`, trained to act as the summary.

</details>

## 3. Search with it

Write `nearest(encoder, tokenizer, query, texts, k)` using cosine similarity between embeddings. Run it on the held-out stories. What do the nearest stories have in common with the query? Is that the similarity you would want from a search engine?

<details>
<summary>Answer</summary>

They share sentence templates and endings: surface form. An encoder trained only on masked tokens was never told what "similar" should mean, so its embeddings reflect whatever helps fill in blanks. Useful embedding models add a second, contrastive stage of training on pairs that are known to match. Lesson 7.3 builds that.

</details>

## 4. Training signal

Write `training_signal(objective, sequence_length, mask_rate)`: the expected number of positions per sequence that contribute to the loss. Compare causal training with masking at 15% and 30% for 64 tokens. Relate the numbers to the lesson's training note.

## 5. Mask rate

Train the lesson's encoder for 3,000 steps at mask rates of 0.15, 0.3 and 0.5 and measure `encoder_fill_accuracy` each time. What happens at 0.5, and why can masking too much hurt?

<details>
<summary>Answer</summary>

More masking gives more signal per step and less context to predict from. At some point the model sees too little of each sequence to work out the answers, and the inputs look less and less like real text.

</details>

## 6. The 80/10/10 rule

Change `mask_tokens` to always use `[MASK]` and retrain. Then measure fill accuracy two ways: with the name replaced by `[MASK]`, and with the name replaced by a *wrong* name, asking the model to correct it. Which version of training handles the second test better?

## 7. Stretch: fine-tune a classifier

Add a linear layer on top of the mean-pooled encoder and fine-tune the whole model to predict whether a story's character is "he" or "she", with the pronouns themselves replaced by `[MASK]`. Compare starting from the pretrained encoder with starting from random weights, using 50 labelled stories.
