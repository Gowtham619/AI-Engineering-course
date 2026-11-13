"""Solutions to the coding exercises for lesson 4.10."""
from __future__ import annotations

import numpy as np

from word_embeddings import Embeddings


def analogy_accuracy(emb: Embeddings, analogies: list[tuple[str, str, str, str]]) -> float:
    """Exercise 1: the share of (a, b, c, expected) analogies answered correctly."""
    return float(np.mean([emb.analogy(a, b, c) == [d] for a, b, c, d in analogies]))


def sentence_vector(emb: Embeddings, sentence: str) -> np.ndarray:
    """Exercise 2: the average of a sentence's word vectors. Unknown words are skipped."""
    rows = [emb.unit[emb.index[word]] for word in sentence.lower().split() if word in emb.index]
    if not rows:
        return np.zeros(emb.unit.shape[1])
    return np.mean(rows, axis=0)


def most_similar_sentence(emb: Embeddings, query: str, candidates: list[str]) -> str:
    """Exercise 2: the candidate whose average vector is closest to the query's."""
    def unit(v: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    q = unit(sentence_vector(emb, query))
    return max(candidates, key=lambda c: float(unit(sentence_vector(emb, c)) @ q))


def concept_direction(emb: Embeddings, pairs: list[tuple[str, str]]) -> np.ndarray:
    """Exercise 3: a unit vector for a concept, as the average difference across word pairs."""
    differences = [emb.unit[emb.index[b]] - emb.unit[emb.index[a]] for a, b in pairs]
    direction = np.mean(differences, axis=0)
    return direction / np.linalg.norm(direction)


def projection(emb: Embeddings, word: str, direction: np.ndarray) -> float:
    """Exercise 3: how far a word lies along a concept direction."""
    return float(emb.unit[emb.index[word]] @ direction)


def remove_direction(emb: Embeddings, direction: np.ndarray) -> Embeddings:
    """Exercise 4: new embeddings with the given direction projected out of every vector."""
    cleaned = emb.unit - np.outer(emb.unit @ direction, direction)
    return Embeddings(cleaned, emb.words)
