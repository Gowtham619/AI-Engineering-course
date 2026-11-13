"""Lesson 4.1: splits, baselines, metrics and data leakage.

    uv run python tracks/04-ml-and-deep-learning/lessons/01-the-ml-workflow/ml_workflow.py
"""
from __future__ import annotations

import numpy as np

# --- Splitting ----------------------------------------------------------------------------

def train_val_test_split(n: int, val_fraction: float = 0.15, test_fraction: float = 0.15,
                         seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffled index arrays for the three sets. Every index appears exactly once."""
    order = np.random.default_rng(seed).permutation(n)
    n_test, n_val = round(n * test_fraction), round(n * val_fraction)
    return order[n_test + n_val:], order[n_test:n_test + n_val], order[:n_test]


def k_fold_indices(n: int, k: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """k (train, validation) index pairs. Each example is in validation exactly once."""
    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    return [(np.concatenate(folds[:i] + folds[i + 1:]), folds[i]) for i in range(k)]


# --- Preprocessing that learns from data -----------------------------------------------------

class Standardizer:
    """Scale each feature to mean 0 and standard deviation 1.

    The mean and standard deviation are learned in fit(). Fit on the training
    set only, then apply the same numbers to validation and test data.
    """

    def fit(self, x: np.ndarray) -> Standardizer:
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.std_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_


# --- Baselines ------------------------------------------------------------------------------

class MajorityClassifier:
    """Always predicts the most common training label. The bar any model must clear."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> MajorityClassifier:
        values, counts = np.unique(y, return_counts=True)
        self.label_ = values[counts.argmax()]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.label_)


class NearestCentroid:
    """Predict the class whose average training example is closest. A simple real model."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> NearestCentroid:
        self.classes_ = np.unique(y)
        self.centroids_ = np.array([x[y == c].mean(axis=0) for c in self.classes_])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        distances = ((x[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[distances.argmin(axis=1)]


# --- Metrics --------------------------------------------------------------------------------

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, positive=1) -> dict[str, int]:
    """True/false positives and negatives for one class treated as "positive"."""
    actual, predicted = y_true == positive, y_pred == positive
    return {"tp": int((actual & predicted).sum()), "fp": int((~actual & predicted).sum()),
            "fn": int((actual & ~predicted).sum()), "tn": int((~actual & ~predicted).sum())}


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray, positive=1) -> tuple[float, float, float]:
    """Precision: of those flagged, how many were right. Recall: of the real
    positives, how many were found. F1: their harmonic mean."""
    c = confusion_counts(y_true, y_pred, positive)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Entry (i, j): how many examples of true class i were predicted as class j."""
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


# --- Leakage ----------------------------------------------------------------------------------

def top_correlated_features(x: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k features most correlated with the label."""
    centred = x - x.mean(axis=0)
    correlation = np.abs(centred.T @ (y - y.mean())) / (np.linalg.norm(centred, axis=0) + 1e-12)
    return np.argsort(-correlation)[:k]


def cross_validated_accuracy(x: np.ndarray, y: np.ndarray, n_features: int, leak: bool,
                             k: int = 5, seed: int = 0) -> float:
    """Cross-validate nearest-centroid on the n_features best features.

    leak=True picks the features using ALL the data before splitting, so the
    validation labels have already influenced the model. leak=False picks them
    inside each fold from the training part only, which is the honest way.
    """
    if leak:
        chosen_everywhere = top_correlated_features(x, y, n_features)
    scores = []
    for train, val in k_fold_indices(len(y), k, seed):
        chosen = chosen_everywhere if leak else top_correlated_features(x[train], y[train], n_features)
        model = NearestCentroid().fit(x[train][:, chosen], y[train])
        scores.append(accuracy(y[val], model.predict(x[val][:, chosen])))
    return float(np.mean(scores))


def pure_noise(n: int = 100, n_features: int = 5000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random features and random labels: there is nothing to learn."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, n_features)), rng.integers(0, 2, size=n)


if __name__ == "__main__":
    x, y = pure_noise()
    print("Random features, random labels: the true accuracy of any model is 50%.")
    print(f"  features chosen on all the data (leak):   {cross_validated_accuracy(x, y, 20, leak=True):.0%}")
    print(f"  features chosen inside each fold (honest): {cross_validated_accuracy(x, y, 20, leak=False):.0%}")
