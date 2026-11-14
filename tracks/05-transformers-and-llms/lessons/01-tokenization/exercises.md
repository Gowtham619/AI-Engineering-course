# Exercises: 5.1 Tokenization

Solutions are in [bpe_tokenizer_solutions.py](bpe_tokenizer_solutions.py).

## 0. By hand

Train BPE on the string `abababcabc`, treating it as one chunk, for three merges. When two pairs are equally frequent, prefer the one whose first symbol is older (original letters in alphabetical order, then merged tokens in the order they were created); if the first symbols are the same, apply the same rule to the second.

1. List the three merges and the new tokens.
2. Write the final tokenization of the training string.
3. Encode `abcab` with your merges.

<details>
<summary>Answers</summary>

1. Counts: `ab` 4, `ba` 2, `bc` 2, `ca` 1. Merge `ab` → `X`: `X X X c X c`. Now `XX` 2, `Xc` 2, `cX` 1. The first symbols tie, and `c` is older than `X`, so merge `Xc` → `Y`: `X X Y Y`. Now `XX`, `XY` and `YY` occur once each; the rule picks `XX` → `Z`: `Z Y Y`.
2. `Z Y Y`: three tokens for ten characters. The new tokens are `ab`, `abc` and `abab`.
3. Apply the merges in order. `ab` → `X`: `X c X`. `Xc` → `Y`: `Y X`. `XX`: none. Two tokens.

The tie rule matters. A different rule gives a different, equally valid tokenizer, which is why real implementations fix one and never change it.

</details>

## 1. A character tokenizer

Write `CharTokenizer(text)` with `encode`, `decode` and `len`: one token per distinct character in the training text. Train it on the story corpus. What is its vocabulary size? What happens when you encode `"Mia"`, and how does the byte-level BPE tokenizer avoid that failure?

## 2. Measure compression

Write `compression(tokenizer, text)` returning characters per token and tokens per word. Compute both for a BPE tokenizer with vocabulary 512 on the story corpus, then on a paragraph of ordinary English it was not trained on. Why is the second so much worse, and what does that tell you about using a tokenizer on text unlike its training data?

<details>
<summary>Answer</summary>

On the corpus it averages about four characters per token; on unfamiliar English it falls towards one or two, because almost none of the words have earned merges. A tokenizer is fitted to its training distribution. This is the same reason production tokenizers are more efficient on English than on under-represented languages.

</details>

## 3. Estimate a bill

Write `cost_usd(tokenizer, text, price_per_million)`. A support bot sends a 1,200-token system prompt with every request and averages 300 tokens of user message and 400 of reply. At $4 per million input tokens and $20 per million output tokens, what does one request cost? What share of the input cost is the system prompt, and what does that suggest?

<details>
<summary>Answer</summary>

Input: 1,500 tokens × $4 / 1M = $0.006. Output: 400 × $20 / 1M = $0.008. Total $0.014. The system prompt is 80% of the input tokens on every request, which makes it the obvious thing to shorten or to cache (lesson 12.8).

</details>

## 4. Truncate by tokens

Write `truncate_to_tokens(tokenizer, text, max_tokens)` returning the longest prefix of the text that fits. Cut the list of tokens, then decode. Why not cut the string at `max_tokens × 4` characters?

## 5. Read the vocabulary

Write `longest_tokens(tokenizer, k)` returning the `k` longest learned tokens. Print the 20 longest for the story tokenizer. What kinds of strings earned their own token? Then print the first 20 merges in training order. What do the earliest merges have in common?

<details>
<summary>Answer</summary>

The longest tokens are whole frequent words with their leading space. The earliest merges are very common short fragments, here `he`, ` t` and then ` the`, followed by pairs such as `ed`, `nd` and `in`: the tokenizer discovers frequent fragments first and assembles words from them.

</details>

## 6. Break the round trip

Find an input for which this function returns something different from its input, and explain why. Then fix it.

```python
def stream(tokenizer, text):
    return "".join(tokenizer.decode([token_id]) for token_id in tokenizer.encode(text))
```

<details>
<summary>Answer</summary>

Any text containing a character that takes more than one byte in UTF-8 and was not merged into a single token: an accented letter, a non-Latin script, an emoji. Each token is then a fragment of a character, and decoding a fragment alone yields a replacement character. Fix it by accumulating bytes and emitting text only when they decode cleanly, for example with an incremental UTF-8 decoder.

</details>

## 7. Stretch: compare with a production tokenizer

If you have `tiktoken` or Hugging Face `tokenizers` installed, encode the same five sentences, in English, in another language, as Python code, as JSON, and as a long number, with a production tokenizer. Tabulate characters per token for each. Which content is most expensive, and by how much?
