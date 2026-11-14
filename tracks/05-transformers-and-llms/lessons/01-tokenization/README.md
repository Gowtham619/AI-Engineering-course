# 5.1 Tokenization

**Time:** about 3 hours. **Prerequisites:** 0.4, 2.3, 4.10.

**After this lesson you can:**

- Explain why language models use sub-word tokens instead of characters or words
- Train a byte-pair-encoding tokenizer and encode and decode text with it
- Predict how tokenization affects cost, context limits and model behaviour
- Diagnose problems that are really tokenization problems

## Why it matters

A language model never sees text. It sees a list of integers, and the tokenizer is what turns one into the other. Everything you pay for and everything you are limited by is counted in tokens: prices, context windows, output limits, rate limits. Lesson 0.4 used the rule of thumb that a token is about four characters. This lesson replaces the rule of thumb with the algorithm.

Tokenization also explains a class of model behaviour that otherwise looks mysterious: trouble counting letters in a word, uneven handling of numbers, higher costs for some languages than others, and code that tokenizes very differently from prose.

## Concept

### Three ways to cut up text

| | Characters | Words | Sub-words |
|---|---|---|---|
| Vocabulary size | Tiny: about 100 | Huge: hundreds of thousands | Chosen: 30,000 to 200,000 |
| Sequence length | Very long | Short | In between |
| Unknown words | Never | Constantly: names, typos, new terms | Never |
| Meaning per token | Almost none | A lot | A useful amount |

Characters make sequences so long that attention, which costs the square of the length (lesson 4.11), becomes expensive, and each token carries almost no meaning. Words are meaningful but the vocabulary is unbounded: any word outside it becomes an "unknown" token, and information is lost.

**Sub-word tokenization** is the compromise every modern model uses. Common words become single tokens. Rare words are split into smaller pieces that are themselves tokens. Nothing is ever unknown, because in the worst case a word is spelled out piece by piece.

### Byte-pair encoding

BPE builds the vocabulary from data. The algorithm is short:

1. Start with a vocabulary of single symbols.
2. Count every adjacent pair of symbols in the training text.
3. Merge the most frequent pair into one new symbol and add it to the vocabulary.
4. Repeat until the vocabulary reaches the size you chose.

The list of merges, in order, **is** the tokenizer.

### Worked example

Train on the string `aaabdaaabac` with three merges.

**Round 1.** Pair counts: `aa` 4, `ab` 2, and `bd`, `da`, `ba`, `ac` once each. Merge `aa` into a new token, `Z`:

```
aaabdaaabac  ->  Z a b d Z a b a c
```

**Round 2.** Now `Za` and `ab` each occur twice. Taking `ab` (the tie is broken in a fixed way), call it `Y`:

```
Z a b d Z a b a c  ->  Z Y d Z Y a c
```

**Round 3.** `ZY` occurs twice. Merge it into `X`:

```
Z Y d Z Y a c  ->  X d X a c
```

Eleven characters became five tokens, and the vocabulary gained `aa`, `ab` and `aaab`. Frequent sequences earned their own tokens, which is the whole idea.

### Encoding and decoding

**Encoding** new text replays the merges in the order they were learned: split the text into base symbols, then apply merge 1 wherever it fits, then merge 2, and so on.

**Decoding** is a lookup: replace each token ID with its piece and join them. It is always exact. Encoding then decoding returns the original text, byte for byte.

### Bytes as the base

What are the "single symbols" to start from? Using characters brings back the unknown-symbol problem: there are over a hundred thousand Unicode characters, and an emoji or a rare script might be missing.

GPT-style tokenizers start from **bytes**. Any text in any language is a sequence of bytes when stored as UTF-8, and there are exactly 256 possible byte values. So the base vocabulary is 256 tokens, and every conceivable string can be encoded. An emoji that was never merged simply costs four tokens, one per byte.

### Pre-tokenization and the leading space

Before merging, text is split into chunks, roughly at word boundaries, and merges are not allowed to cross chunk boundaries. This keeps tokens aligned with words and makes training fast, because each distinct word is processed once however often it appears.

By convention the space *before* a word belongs to that word's chunk. So ` the`, with a leading space, is a different token from `the` at the start of a line. It is a detail with real consequences: a prompt ending in a space, or a label written without one, can tokenize differently from what the model saw most often in training.

### Special tokens

Models reserve tokens that never arise from text: an end-of-text marker, and in chat models, markers for the start and end of each message and role. They are added to the vocabulary directly and are never split. The "messages" you send to a chat API are converted into one token sequence with these markers between them; the model sees a single stream.

### What vocabulary size trades off

On this lesson's story corpus:

| Vocabulary | Tokens for the corpus | Characters per token |
|---|---|---|
| 256 (bytes only) | 395,909 | 1.00 |
| 300 | 227,897 | 1.74 |
| 400 | 148,133 | 2.67 |
| 512 | 96,981 | 4.08 |

A bigger vocabulary gives shorter sequences, which means more text fits in a context window and each token carries more meaning. The cost is a larger embedding table and output layer, and rarer tokens that the model sees fewer examples of. Production tokenizers settle between about 30,000 and 200,000.

### How tokenization shapes behaviour

Tokens are the model's atoms. It cannot see inside them unless it has learned to.

- **Spelling and counting letters.** ` strawberry` may be one token or two. The model does not see ten letters; it sees an ID. Questions about the letters in a word require it to recall a spelling, not to look.
- **Numbers.** Long numbers split into chunks of digits in ways that have nothing to do with place value, which is one reason raw arithmetic is unreliable and tool use is better.
- **Other languages.** A tokenizer trained mostly on English gives English words single tokens and spends several on words from less-represented languages. The same meaning costs more tokens, more money and more context.
- **Code and structured data.** Indentation, brackets and identifiers tokenize differently from prose. JSON spends many tokens on punctuation.
- **Rare words and names** are split into several pieces. In the demo, the unseen word "astronaut" becomes six tokens.

## Build it from scratch

The tokenizer is in [src/aicourse/bpe.py](../../../../src/aicourse/bpe.py), about 150 lines, in the shared package because later lessons tokenize with it. [bpe_tokenizer.py](bpe_tokenizer.py) runs the demonstration and [test_bpe_tokenizer.py](test_bpe_tokenizer.py) tests it. It needs no dependencies and trains in a fraction of a second:

```bash
uv run python tracks/05-transformers-and-llms/lessons/01-tokenization/bpe_tokenizer.py
```

```
mia the rabbit found a shiny shell.
['m', 'ia', ' the', ' rabbit', ' found', ' a', ' shiny', ' shell', '.']

unseen words: ['the', ' a', 'st', 'r', 'on', 'au', 't', ' p', 'h', 'o', 't', 'og', 'r', 'ap', 'he', 'd', ...]
other scripts:  [104, 195, 169, 284, 111, 32, 240, 159, 153, 130] -> 'héllo 🙂'
```

Words the corpus uses often, ` rabbit` and ` shiny`, are single tokens, each with its leading space. Words it never saw are spelled out in fragments. And text in a script it never saw still round-trips exactly, through raw bytes.

The training loop:

```python
sequences = {tuple(chunk.encode("utf-8")): count
             for chunk, count in Counter(CHUNK.findall(text)).items()}
for new_id in range(256, vocab_size):
    counts = pair_counts(sequences)
    pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
    self.merges[pair] = new_id
    self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
    sequences = {merge(seq, pair, new_id): freq for seq, freq in sequences.items()}   # simplified
```

Two implementation points. Counting each distinct chunk once, weighted by its frequency, is what makes this fast: the corpus has 400,000 characters and only about a hundred distinct words. And ties between equally frequent pairs are broken by a fixed rule, so training the same text twice gives the same tokenizer. A tokenizer that is not reproducible would silently change what every token ID means.

Encoding a chunk applies the earliest-learned merge that is present, repeatedly:

```python
candidates = [p for p in zip(ids, ids[1:]) if p in self.merges]
pair = min(candidates, key=lambda p: self.merges[p])      # lowest ID = learned first
ids = merge(ids, pair, self.merges[pair])
```

The last test in the file is worth understanding: `é` is two bytes, hence two tokens. Decoding them together gives `é`. Decoding them one at a time gives garbage. That is exactly the bug that shows broken characters when a streaming response is printed token by token; the fix is to buffer bytes until they form a complete character.

## In production

- **Use the tokenizer that belongs to the model.** Token IDs mean nothing across models. Hugging Face `tokenizers` and `tiktoken` are the common libraries; each model ships with its own vocabulary.
- **Count tokens with the provider's tool**, not with a different model's tokenizer or the four-characters rule. Providers offer token-counting endpoints, and counts differ noticeably between model families.
- **Other algorithms.** WordPiece (BERT) and SentencePiece's unigram model are alternatives to BPE with the same goal. SentencePiece treats whitespace as an ordinary symbol, which suits languages without spaces between words.
- **Chat templates.** Each model has a fixed way of laying out roles and messages with special tokens. Using the wrong template with an open model degrades output badly and produces no error. Hugging Face tokenizers provide `apply_chat_template`.
- **Never let user text create special tokens.** If a user can type the literal end-of-message marker and have it encoded as the special token, they can forge conversation structure. Encode user content with special tokens disabled.
- **Budgeting.** Truncate by tokens, not characters (exercise 4), and leave room for the reply: input plus output must fit the context window.

## Pitfalls

- **Estimating tokens by characters or words** for anything that matters, especially non-English text and code.
- **Mixing tokenizers.** Counting with one model's tokenizer and sending to another.
- **Trailing spaces in prompts.** They change the last token and can change the output.
- **Decoding a stream token by token** and printing broken characters.
- **Assuming one word is one token**, or that a token is a word.
- **Changing a tokenizer after training.** The model's embedding table is indexed by token ID; a different tokenizer scrambles it.
- **Expecting character-level skill** from a model that sees tokens: exact letter counts, reversing strings, strict character limits.

## Exercises

See [exercises.md](exercises.md). Solutions: [bpe_tokenizer_solutions.py](bpe_tokenizer_solutions.py).

## Quiz

1. Why not tokenize by words?
2. What does one step of BPE training do?
3. Why do GPT-style tokenizers start from bytes?
4. Why are ` the` and `the` different tokens?
5. What does a larger vocabulary cost, and what does it buy?
6. Why can a model struggle to count the letters in a word?

<details>
<summary>Answers</summary>

1. The vocabulary is unbounded, so unseen words, names and typos would have no token.
2. Finds the most frequent adjacent pair of tokens and merges it into a new token.
3. Every text is a sequence of bytes and there are only 256 values, so nothing can ever be unknown.
4. The space before a word is part of that word's token, so a word after a space and the same word at the start of text encode differently.
5. A larger embedding table and output layer, and rarer tokens; in return, shorter sequences and more meaning per token.
6. It sees token IDs, not letters. A word may be a single token, so its spelling is not visible in the input.

</details>

## Interview questions

1. **Explain byte-pair encoding.** Start from base symbols, repeatedly merge the most frequent adjacent pair, record the merges; encode by replaying them; byte-level base for full coverage.
2. **Why sub-word tokenization?** Bounded vocabulary with no unknown tokens, reasonable sequence lengths, shared pieces across related words.
3. **How does tokenization affect cost and context limits?** Everything is counted in tokens; token-to-character ratios vary by language, content type and model; always measure with the model's own tokenizer.
4. **A user reports that the model miscounts characters or mishandles a long number. Why?** The model operates on tokens that do not align with characters or digits; route such tasks to code or a tool.
5. **What are special tokens and chat templates, and what is the security concern?** Reserved tokens marking message and role boundaries; user input must not be able to inject them.
6. **You are fine-tuning and want to add domain terms as new tokens. What has to change?** The tokenizer, and the model's embedding and output matrices must be resized, with the new rows initialized and trained; usually not worth it compared with letting the terms be split.
