"""A synthetic text corpus for search projects.

Real text has a few very common words and a long tail of rare ones (Zipf's
law). This generator reproduces that shape with made-up words, from a seed, so
a 100,000-document corpus is available offline and identical on every run.

    from aicourse.corpus import generate_corpus
    docs = generate_corpus(1_000)
"""
from __future__ import annotations

import random
from itertools import accumulate

_ONSETS = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w",
           "z", "br", "ch", "cl", "dr", "fl", "gr", "pl", "pr", "sh", "sl", "st", "th", "tr"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "ou"]
_CODAS = ["", "", "", "n", "r", "s", "t", "l", "m"]


def make_vocabulary(size: int = 5_000, seed: int = 0) -> list[str]:
    """`size` distinct pronounceable made-up words. Index 0 will be the most common."""
    rng = random.Random(seed)
    words: list[str] = []
    seen: set[str] = set()
    while len(words) < size:
        syllables = rng.choice([1, 2, 2, 3, 3, 4])
        word = "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)
                       for _ in range(syllables))
        if word not in seen:
            seen.add(word)
            words.append(word)
    return words


def generate_corpus(n_docs: int, seed: int = 0, vocabulary_size: int = 5_000,
                    min_words: int = 6, max_words: int = 16) -> list[str]:
    """`n_docs` short documents whose word frequencies follow Zipf's law:
    the word of rank r is used in proportion to 1 / r."""
    vocabulary = make_vocabulary(vocabulary_size, seed)
    cumulative = list(accumulate(1 / rank for rank in range(1, vocabulary_size + 1)))
    rng = random.Random(seed + 1)
    return [
        " ".join(rng.choices(vocabulary, cum_weights=cumulative,
                             k=rng.randint(min_words, max_words)))
        for _ in range(n_docs)
    ]
