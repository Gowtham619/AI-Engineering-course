"""Lesson 3.5: probability, conditional probability, Bayes' rule and expectation."""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence

Distribution = Mapping[object, float]


def is_distribution(p: Distribution, tolerance: float = 1e-9) -> bool:
    """Probabilities must be non-negative and add up to 1."""
    return all(v >= 0 for v in p.values()) and abs(sum(p.values()) - 1) <= tolerance


def expectation(p: Mapping[float, float]) -> float:
    """The long-run average: each value weighted by its probability."""
    return sum(value * probability for value, probability in p.items())


def variance(p: Mapping[float, float]) -> float:
    """The expected squared distance from the mean."""
    mean = expectation(p)
    return sum(probability * (value - mean) ** 2 for value, probability in p.items())


def estimate_probability(event: Callable[[random.Random], bool], trials: int, seed: int = 0) -> float:
    """Monte Carlo: run the experiment many times and count how often the event happens."""
    rng = random.Random(seed)
    return sum(event(rng) for _ in range(trials)) / trials


# --- Joint, marginal and conditional -----------------------------------------------------

def marginal(joint: Mapping[tuple, float], axis: int) -> dict[object, float]:
    """Sum a joint distribution over the other variable."""
    totals: defaultdict[object, float] = defaultdict(float)
    for outcome, probability in joint.items():
        totals[outcome[axis]] += probability
    return dict(totals)


def conditional(joint: Mapping[tuple, float], given_axis: int, given_value: object) -> dict[object, float]:
    """P(other | given): keep the matching rows and rescale them to sum to 1."""
    other = 1 - given_axis
    kept = {outcome[other]: p for outcome, p in joint.items() if outcome[given_axis] == given_value}
    total = sum(kept.values())
    return {value: p / total for value, p in kept.items()}


def independent(joint: Mapping[tuple, float], tolerance: float = 1e-9) -> bool:
    """Two variables are independent when every joint probability equals the
    product of the two marginals: knowing one tells you nothing about the other."""
    first, second = marginal(joint, 0), marginal(joint, 1)
    return all(abs(joint.get((a, b), 0.0) - first[a] * second[b]) <= tolerance
               for a in first for b in second)


# --- Bayes' rule --------------------------------------------------------------------------

def bayes(prior: float, true_positive_rate: float, false_positive_rate: float) -> float:
    """P(condition | positive result).

        P(H | E) = P(E | H) P(H) / P(E)
        P(E)     = P(E | H) P(H) + P(E | not H) P(not H)
    """
    evidence = true_positive_rate * prior + false_positive_rate * (1 - prior)
    return true_positive_rate * prior / evidence


# --- A classifier built from Bayes' rule ---------------------------------------------------

def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


class NaiveBayes:
    """Text classification by Bayes' rule, assuming words are independent given the class.

        P(class | words)  is proportional to  P(class) * product of P(word | class)

    Work in logarithms: multiplying many small probabilities underflows to
    zero, while adding their logs does not.
    """

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> NaiveBayes:
        self.class_counts = Counter(labels)
        self.word_counts: dict[str, Counter[str]] = {label: Counter() for label in self.class_counts}
        for text, label in zip(texts, labels):
            self.word_counts[label].update(_words(text))
        self.vocabulary = {word for counts in self.word_counts.values() for word in counts}
        return self

    def _log_word_probability(self, word: str, label: str) -> float:
        # Add-one smoothing: a word never seen with a class gets a small
        # probability instead of zero, which would wipe out the whole product.
        counts = self.word_counts[label]
        return math.log((counts[word] + 1) / (sum(counts.values()) + len(self.vocabulary)))

    def log_scores(self, text: str) -> dict[str, float]:
        total = sum(self.class_counts.values())
        words = [w for w in _words(text) if w in self.vocabulary]
        return {
            label: math.log(count / total) + sum(self._log_word_probability(w, label) for w in words)
            for label, count in self.class_counts.items()
        }

    def predict_proba(self, text: str) -> dict[str, float]:
        scores = self.log_scores(text)
        top = max(scores.values())
        unnormalized = {label: math.exp(score - top) for label, score in scores.items()}
        total = sum(unnormalized.values())
        return {label: value / total for label, value in unnormalized.items()}

    def predict(self, text: str) -> str:
        scores = self.log_scores(text)
        return max(scores, key=lambda label: scores[label])
