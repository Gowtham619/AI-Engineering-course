"""Lesson 4.10: learning word vectors from co-occurrence, two ways.

    uv run python tracks/04-ml-and-deep-learning/lessons/10-word-embeddings/word_embeddings.py

Needs only NumPy. The corpus is generated, so the structure the embeddings
should discover is known in advance.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

# --- A corpus with known structure -----------------------------------------------------------

ROYAL = {"king": "male", "queen": "female", "prince": "male", "princess": "female"}
COMMON = {"man": "male", "woman": "female", "boy": "male", "girl": "female"}
YOUNG = {"prince", "princess", "boy", "girl"}
ANIMALS = ["cat", "dog", "horse", "rabbit"]
FOODS = ["bread", "cheese", "apple", "soup"]
PRONOUN = {"male": ("he", "his"), "female": ("she", "her")}


def make_corpus(n_sentences: int = 12_000, seed: int = 0) -> list[list[str]]:
    """Sentences in which a word's neighbours depend on what kind of word it is.

    Royal words appear with crowns and palaces, male words with "he" and
    "his", young ones with "young", animals with tails, foods with eating.
    """
    rng = np.random.default_rng(seed)
    people = {**ROYAL, **COMMON}
    names = list(people)
    sentences = []
    for _ in range(n_sentences):
        kind = rng.integers(0, 6)
        if kind <= 2:                                            # sentences about a person
            person = names[rng.integers(len(names))]
            he, his = PRONOUN[people[person]]
            age = "young" if person in YOUNG else "old"
            if person in ROYAL:
                place, thing = rng.choice(["palace", "castle"]), rng.choice(["crown", "throne"])
                options = [f"the {age} {person} wears {his} {thing} in the {place}",
                           f"{he} is the {person} and {he} rules from {his} {place}",
                           f"the {person} sits on {his} {thing} because {he} is royal"]
            else:
                place, thing = rng.choice(["village", "farm"]), rng.choice(["coat", "hat"])
                options = [f"the {age} {person} wears {his} {thing} in the {place}",
                           f"{he} is a {person} and {he} works on {his} {place}",
                           f"the {person} mends {his} {thing} because {he} is poor"]
            sentence = options[rng.integers(3)]
        elif kind <= 4:                                          # sentences about an animal
            animal, other = rng.choice(ANIMALS, size=2, replace=False)
            options = [f"the {animal} has soft fur and a long tail",
                       f"the {animal} chases the {other} across the field",
                       f"a {animal} is a pet with fur and a tail"]
            sentence = options[rng.integers(3)]
        else:                                                    # sentences about food
            food, other = rng.choice(FOODS, size=2, replace=False)
            options = [f"we eat fresh {food} and {other} for dinner",
                       f"the cook serves warm {food} on a plate",
                       f"fresh {food} tastes good with {other}"]
            sentence = options[rng.integers(3)]
        sentences.append(sentence.split())
    return sentences


def build_vocabulary(sentences: list[list[str]]) -> tuple[list[str], dict[str, int], np.ndarray]:
    """(words, word -> index, counts), most frequent first."""
    counts = Counter(word for sentence in sentences for word in sentence)
    words = [word for word, _ in counts.most_common()]
    return words, {word: i for i, word in enumerate(words)}, np.array([counts[w] for w in words])


def skipgram_pairs(sentences: list[list[str]], index: dict[str, int], window: int = 2) -> np.ndarray:
    """Every (centre word, nearby word) pair, as an array of index pairs.

    "Nearby" means within `window` positions on either side.
    """
    pairs = []
    for sentence in sentences:
        ids = [index[w] for w in sentence]
        for i, centre in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    pairs.append((centre, ids[j]))
    return np.array(pairs)


# --- Method 1: skip-gram with negative sampling (word2vec) --------------------------------------

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def train_skipgram(pairs: np.ndarray, counts: np.ndarray, dim: int = 24, epochs: int = 3,
                   negatives: int = 5, learning_rate: float = 0.05, batch_size: int = 256,
                   seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Learn a vector per word such that words appearing near each other score high.

    For each real (centre, context) pair, also draw `negatives` random words
    that were *not* nearby. Train a logistic classifier, on dot products of
    the vectors, to tell the real pair from the fakes. The classifier is
    thrown away; the vectors are what we keep.
    """
    rng = np.random.default_rng(seed)
    vocabulary = len(counts)
    centre_vectors = rng.normal(scale=0.1, size=(vocabulary, dim))
    context_vectors = np.zeros((vocabulary, dim))
    noise = counts ** 0.75                       # frequent words are sampled more, but less than proportionally
    noise = noise / noise.sum()
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(pairs))
        total = 0.0
        for start in range(0, len(order), batch_size):
            batch = pairs[order[start:start + batch_size]]
            centre, context = batch[:, 0], batch[:, 1]
            negative = rng.choice(vocabulary, size=(len(batch), negatives), p=noise)

            v = centre_vectors[centre]                                   # (batch, dim)
            u_pos = context_vectors[context]                             # (batch, dim)
            u_neg = context_vectors[negative]                            # (batch, negatives, dim)
            p_pos = sigmoid(np.einsum("bd,bd->b", v, u_pos))             # should be near 1
            p_neg = sigmoid(np.einsum("bd,bkd->bk", v, u_neg))           # should be near 0
            total += float(-np.log(p_pos + 1e-10).sum() - np.log(1 - p_neg + 1e-10).sum())

            # Gradients of the logistic loss: (prediction - target) times the other vector.
            g_pos = (p_pos - 1)[:, None]                                 # (batch, 1)
            g_neg = p_neg[:, :, None]                                    # (batch, negatives, 1)
            grad_v = g_pos * u_pos + (g_neg * u_neg).sum(axis=1)
            np.add.at(context_vectors, context, -learning_rate * g_pos * v)
            np.add.at(context_vectors, negative, -learning_rate * g_neg * v[:, None, :])
            np.add.at(centre_vectors, centre, -learning_rate * grad_v)
        losses.append(total / len(pairs))
    return centre_vectors, losses


# --- Method 2: count, reweight, factorize -------------------------------------------------------

def cooccurrence_matrix(pairs: np.ndarray, vocabulary: int) -> np.ndarray:
    """Entry (i, j): how many times word j appeared near word i."""
    matrix = np.zeros((vocabulary, vocabulary))
    np.add.at(matrix, (pairs[:, 0], pairs[:, 1]), 1)
    return matrix


def ppmi(counts: np.ndarray) -> np.ndarray:
    """Positive pointwise mutual information.

    Raw counts are dominated by common words such as "the". PMI asks how much
    more often two words co-occur than they would by chance:
    log( P(i, j) / (P(i) P(j)) ). Negative values are clipped to zero.
    """
    total = counts.sum()
    row, column = counts.sum(axis=1, keepdims=True), counts.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(counts * total / (row * column))
    return np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)


def svd_embeddings(matrix: np.ndarray, dim: int) -> np.ndarray:
    """Compress each word's row to `dim` numbers with a truncated SVD (lesson 3.2)."""
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    return u[:, :dim] * np.sqrt(s[:dim])


# --- Using the vectors ---------------------------------------------------------------------------

class Embeddings:
    def __init__(self, vectors: np.ndarray, words: list[str]) -> None:
        self.words = words
        self.index = {word: i for i, word in enumerate(words)}
        self.unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def similarity(self, a: str, b: str) -> float:
        return float(self.unit[self.index[a]] @ self.unit[self.index[b]])

    def nearest(self, vector: np.ndarray, k: int, exclude: set[str] = frozenset()) -> list[str]:
        scores = self.unit @ (vector / np.linalg.norm(vector))
        ranked = [self.words[i] for i in np.argsort(-scores)]
        return [w for w in ranked if w not in exclude][:k]

    def most_similar(self, word: str, k: int = 3) -> list[str]:
        return self.nearest(self.unit[self.index[word]], k, exclude={word})

    def analogy(self, a: str, b: str, c: str, k: int = 1) -> list[str]:
        """a is to b as c is to ? Computed as b - a + c."""
        vector = self.unit[self.index[b]] - self.unit[self.index[a]] + self.unit[self.index[c]]
        return self.nearest(vector, k, exclude={a, b, c})


if __name__ == "__main__":
    sentences = make_corpus()
    words, index, counts = build_vocabulary(sentences)
    pairs = skipgram_pairs(sentences, index)
    print(f"{len(sentences):,} sentences, {len(words)} distinct words, {len(pairs):,} training pairs\n")

    vectors, losses = train_skipgram(pairs, counts)
    methods = {"skip-gram": Embeddings(vectors, words),
               "PPMI + SVD": Embeddings(svd_embeddings(ppmi(cooccurrence_matrix(pairs, len(words))), 24), words)}
    print(f"skip-gram loss per pair: {losses[0]:.2f} -> {losses[-1]:.2f}\n")
    for name, emb in methods.items():
        print(name)
        for word in ("cat", "bread", "queen"):
            print(f"  nearest to {word:6}: {emb.most_similar(word)}")
        for a, b, c in (("man", "king", "woman"), ("king", "queen", "prince"), ("man", "boy", "woman")):
            print(f"  {a} : {b} = {c} : {emb.analogy(a, b, c)[0]}")
        print()
