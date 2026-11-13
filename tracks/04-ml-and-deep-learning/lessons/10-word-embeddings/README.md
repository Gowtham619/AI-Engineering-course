# 4.10 Word embeddings

**Time:** about 3.5 hours. **Prerequisites:** 3.1, 3.2, 4.2.

**After this lesson you can:**

- Explain why words are represented as dense vectors and what makes those vectors useful
- Train word2vec's skip-gram model with negative sampling
- Build embeddings a second way, from co-occurrence counts and an SVD
- State what static word embeddings cannot do, and what replaced them

## Why it matters

A neural network computes with numbers, so words must become numbers. How they do is one of the most consequential ideas in the field: represent each word as a vector learned from the company it keeps, so that similar words get similar vectors. Everything downstream depends on it. The first layer of every language model is an embedding table. The embedding models behind semantic search and RAG (Track 7) are this idea extended from words to whole passages.

word2vec is the cleanest place to learn it. It is a small model, it trains in seconds, and its results, such as vector arithmetic that solves analogies, show vividly that meaning can be captured geometrically.

## Concept

### From one-hot to dense

The naive representation gives each word an index and a **one-hot** vector: all zeros except a 1 at that index. With a 50,000-word vocabulary, each word is a 50,000-dimensional vector.

It has a fatal flaw: every pair of distinct words is equally different. "Cat" is as far from "dog" as from "carburettor". Nothing learned about one word transfers to another.

An **embedding** is a short, dense vector, a few hundred numbers, in which **distance reflects meaning**. Similar words are close; a model that learns something about "cat" has learned something about "dog".

### The distributional hypothesis

Where does meaning come from, without anyone labelling it? From context.

> You shall know a word by the company it keeps. — J. R. Firth

Words that appear in similar contexts tend to have similar meanings. "Cat" and "dog" both occur near "pet", "fur", "tail" and "chases". If a model is trained to predict a word's neighbours, words with similar neighbours must end up with similar vectors, because they have to make the same predictions.

This is self-supervised learning: the text provides its own training signal, the idea behind language model pretraining.

### Skip-gram

word2vec's **skip-gram** model turns that into a training task. For each word in the corpus, the **centre** word, take the words within a small **window** around it as **context** words. Each (centre, context) pair is a training example.

For "the cat chases the dog" with a window of 2, the centre word `chases` produces pairs with `the`, `cat`, `the` and `dog`.

The model has two vectors per word: one used when the word is the centre, one when it is a context word. A pair's **score** is the dot product of the centre vector with the context vector. Training pushes scores up for pairs that really occur.

### Negative sampling

Pushing real pairs' scores up is not enough: the model could score every pair highly. It also needs examples of pairs that do *not* occur.

**Negative sampling** supplies them. For each real pair, draw a few random words as fake contexts. Then train a logistic classifier (lesson 4.2) to distinguish real from fake:

```
real pair:   sigmoid(v_centre · u_context)  should be near 1
fake pairs:  sigmoid(v_centre · u_random)   should be near 0
```

The gradients are the familiar "prediction minus target, times the other vector". Each update touches only a handful of vectors, which is what made word2vec fast enough to train on billions of words.

Negatives are drawn in proportion to word frequency raised to the power 0.75, which samples rare words a little more often than their raw frequency would.

The classifier itself is discarded. **The vectors are the product.**

### A second route: count and factorize

There is an older approach that reaches a similar place by a different road, and it uses only tools you already have.

1. **Count** how often each word appears near each other word: a vocabulary × vocabulary co-occurrence matrix.
2. **Reweight** it. Raw counts are dominated by words like "the" that occur near everything. **Pointwise mutual information** compares how often two words co-occur with how often they would by chance: `log( P(i, j) / (P(i) · P(j)) )`. Clip negatives to zero, giving **PPMI**.
3. **Factorize** the matrix with a truncated SVD (lesson 3.2), keeping a few dozen dimensions.

In a 6,000-sentence sample of this lesson's corpus, "cat" appears within two words of "the" 815 times and next to "chases" 327 times. After reweighting, "chases" scores 2.36 and "the" 1.41: the rarer neighbour is the more informative one.

It has been shown that skip-gram with negative sampling is implicitly factorizing a shifted PMI matrix. The two methods are closer relatives than they look, and GloVe is a well-known method that sits between them.

### What the vectors capture

Train both methods on a small corpus about royalty, ordinary people, animals and food:

```
skip-gram
  nearest to cat   : ['dog', 'horse', 'rabbit']
  nearest to bread : ['apple', 'cheese', 'soup']
  nearest to queen : ['princess', 'king', 'woman']
  man : king = woman : queen
  king : queen = prince : princess
  man : boy = woman : girl
```

Nobody told the model that cats and dogs are animals, or that a queen is a female king. It worked that out from which words appear near which.

**Analogies.** "Man is to king as woman is to ?" is answered by arithmetic: `king − man + woman`, then find the nearest word. It works because the difference between two vectors encodes a relationship. `king − man` is, roughly, "royalty". `woman − man` is "female". Those differences point in consistent directions: the offset from `king` to `queen` is nearly parallel to the offset from `man` to `woman`.

Concepts are directions in the space. That idea, that a model's internal representations encode features as directions, turns out to hold deep inside large language models too, and it is the foundation of current interpretability research.

A caution on scale: this corpus was constructed so that the structure is clean, and all the analogies come out right. On real text, analogy accuracy is far from perfect, and the famous examples are the ones that work.

### Limitations

**One vector per word.** "Bank" gets a single vector, whether the sentence is about a river or about money. A static embedding cannot represent meaning that depends on context.

**No word order.** Averaging word vectors to represent a sentence gives the same result for "the dog chases the cat" and "the cat chases the dog".

**Unknown words.** A word not in the training vocabulary has no vector.

**Bias.** Embeddings absorb the associations in their training text, including stereotypes about gender, ethnicity and more. A model trained on historical text encodes historical prejudice, as measurable directions in the space.

**Contextual embeddings** address the first two. A transformer starts from a static embedding per token and then, through attention (the next lesson), produces a different vector for each token *in its context*: "bank" by a river and "bank" with money come out different. Sub-word tokenization (lesson 5.1) addresses the third. The fourth remains an active concern for every model.

## Build it from scratch

[word_embeddings.py](word_embeddings.py), tested in [test_word_embeddings.py](test_word_embeddings.py). It needs only NumPy and takes about three seconds:

```bash
uv run python tracks/04-ml-and-deep-learning/lessons/10-word-embeddings/word_embeddings.py
```

The training step, for a batch of pairs:

```python
v = centre_vectors[centre]                                   # (batch, dim)
u_pos = context_vectors[context]                             # (batch, dim)
u_neg = context_vectors[negative]                            # (batch, negatives, dim)
p_pos = sigmoid(np.einsum("bd,bd->b", v, u_pos))             # should be near 1
p_neg = sigmoid(np.einsum("bd,bkd->bk", v, u_neg))           # should be near 0

g_pos = (p_pos - 1)[:, None]                                 # prediction minus target
g_neg = p_neg[:, :, None]
grad_v = g_pos * u_pos + (g_neg * u_neg).sum(axis=1)
np.add.at(context_vectors, context, -learning_rate * g_pos * v)
np.add.at(context_vectors, negative, -learning_rate * g_neg * v[:, None, :])
np.add.at(centre_vectors, centre, -learning_rate * grad_v)
```

`centre_vectors[centre]` is an embedding lookup: selecting rows of a matrix (lesson 3.1). `np.add.at` is used for the updates because the same word can appear several times in a batch, and each occurrence must contribute; plain indexed assignment would keep only the last.

The count-based route is three short functions: `cooccurrence_matrix`, `ppmi` and `svd_embeddings`.

The corpus is generated from templates, so the structure the embeddings ought to find is known beforehand: which words are royal, which are male or female, which are young. That makes the tests exact. `test_the_gender_offset_is_the_same_direction_across_pairs` checks the geometric claim directly: the `king → queen` offset has a cosine above 0.5 with the `man → woman` offset, and is not aligned with an unrelated difference.

## In production

- **Static word vectors are rarely used directly now.** For representing text, use a sentence-embedding model (lesson 7.4), which produces one context-aware vector for a whole passage.
- **`nn.Embedding`** is the embedding table inside every transformer: a `(vocabulary, dimension)` matrix, looked up by token ID and trained with the rest of the model.
- **Pretrained static vectors** such as GloVe and fastText are still useful as cheap features where a transformer is too costly. fastText builds vectors from character n-grams, so it can handle unseen words.
- **The training recipe survives** in modern embedding models: they are trained contrastively, pulling related texts together and pushing unrelated ones apart, with other items in the batch serving as negatives. That is negative sampling, scaled up.
- **Evaluate embeddings on your task**, not on analogy benchmarks. For retrieval, measure recall on real queries.
- **Audit for bias** when embeddings feed decisions about people.

## Pitfalls

- **Too little data.** Embeddings need many occurrences of each word in varied contexts.
- **Comparing vectors from different models or training runs.** The spaces are unrelated: only relationships within one space are meaningful.
- **Using dot product when vectors are not normalized.** Frequent words tend to have longer vectors and will dominate. Use cosine similarity.
- **Averaging word vectors and expecting sentence meaning.** Word order and negation are lost.
- **Treating nearest neighbours as synonyms.** Words with similar contexts include antonyms: "hot" and "cold" appear in the same sentences.
- **Trusting analogy examples as evidence of understanding.** They are cherry-picked on real data.
- **Ignoring bias** because the model was "just trained on text".

## Exercises

See [exercises.md](exercises.md). Solutions: [word_embeddings_solutions.py](word_embeddings_solutions.py).

## Quiz

1. What is wrong with one-hot vectors as word representations?
2. State the distributional hypothesis.
3. In skip-gram, what are the training examples?
4. Why does skip-gram need negative samples?
5. Why does `king − man + woman` land near `queen`?
6. Name two things a static word embedding cannot represent.

<details>
<summary>Answers</summary>

1. Every pair of words is equally distant, so they carry no notion of similarity, and they are enormous.
2. Words that occur in similar contexts tend to have similar meanings.
3. Pairs of a centre word and a word within a small window around it.
4. Without examples of pairs that do not occur, the model could score every pair highly; negatives give it something to push apart.
5. Differences between vectors encode relationships as consistent directions: the male-to-female offset is roughly the same for `man → woman` and `king → queen`.
6. Different meanings of the same word in different contexts, and word order (also: words outside its vocabulary).

</details>

## Interview questions

1. **What is a word embedding and how is it learned?** A dense vector per word such that similar words are close; learned by predicting context (skip-gram, CBOW) or by factorizing co-occurrence statistics; self-supervised.
2. **Explain skip-gram with negative sampling.** Centre and context vectors, dot-product scores, a logistic loss on real pairs against sampled fake ones; why it is cheaper than a softmax over the whole vocabulary.
3. **Static versus contextual embeddings.** One vector per word type against one per token occurrence; polysemy; how transformers produce the latter.
4. **How would you represent a sentence as a vector?** Averaging word vectors as a weak baseline; a trained sentence-embedding model as the standard; the loss of word order in averaging.
5. **Where does bias in embeddings come from, and what can be done?** From associations in the training corpus; measure it with direction-based tests, mitigate by data curation, debiasing projections and downstream evaluation, none of which fully removes it.
6. **How does this relate to the embedding models used in RAG?** The same principle, similar things close together, applied to passages, with transformer encoders and contrastive training on pairs of related texts.
