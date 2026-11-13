import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from ml_workflow import (MajorityClassifier, NearestCentroid, Standardizer, accuracy,
                         confusion_counts, confusion_matrix, cross_validated_accuracy,
                         k_fold_indices, precision_recall_f1, pure_noise, train_val_test_split)


def test_split_is_a_partition():
    train, val, test = train_val_test_split(1000)
    assert (len(train), len(val), len(test)) == (700, 150, 150)
    assert sorted(np.concatenate([train, val, test])) == list(range(1000))
    assert np.array_equal(train, train_val_test_split(1000)[0])           # reproducible
    assert not np.array_equal(train, train_val_test_split(1000, seed=1)[0])


def test_k_fold_uses_every_example_for_validation_exactly_once():
    folds = k_fold_indices(103, k=5)
    assert len(folds) == 5
    assert sorted(np.concatenate([val for _, val in folds])) == list(range(103))
    for train, val in folds:
        assert set(train).isdisjoint(val) and len(train) + len(val) == 103


def test_standardizer_uses_training_statistics_only():
    train = np.array([[1.0, 10.0], [3.0, 10.0]])
    scaler = Standardizer().fit(train)
    assert np.allclose(scaler.transform(train), [[-1.0, 0.0], [1.0, 0.0]])   # constant column: no division by 0
    # New data is scaled with the *training* mean and std, whatever its own statistics are.
    assert np.allclose(scaler.transform(np.array([[5.0, 10.0]])), [[3.0, 0.0]])


Y_TRUE = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
Y_PRED = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])


def test_confusion_counts_and_derived_metrics():
    assert confusion_counts(Y_TRUE, Y_PRED) == {"tp": 3, "fp": 1, "fn": 1, "tn": 5}
    precision, recall, f1 = precision_recall_f1(Y_TRUE, Y_PRED)
    assert (precision, recall, f1) == pytest.approx((0.75, 0.75, 0.75))
    assert accuracy(Y_TRUE, Y_PRED) == 0.8
    assert precision_recall_f1(Y_TRUE, np.zeros(10, dtype=int)) == (0.0, 0.0, 0.0)


def test_accuracy_hides_failure_on_a_rare_class():
    y_true = np.array([1] * 5 + [0] * 95)
    always_negative = np.zeros(100, dtype=int)
    assert accuracy(y_true, always_negative) == 0.95        # looks excellent
    assert precision_recall_f1(y_true, always_negative)[1] == 0.0   # finds none of the positives


def test_confusion_matrix():
    matrix = confusion_matrix(np.array([0, 0, 1, 2, 2, 2]), np.array([0, 1, 1, 2, 2, 0]), 3)
    assert matrix.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]
    assert matrix.trace() == 4 and matrix.sum() == 6        # the diagonal holds the correct ones


@pytest.fixture(scope="module")
def cancer():
    data = load_breast_cancer()
    return data.data, data.target


def test_a_real_model_must_beat_the_majority_baseline(cancer):
    x, y = cancer
    train, _, test = train_val_test_split(len(y))
    baseline = accuracy(y[test], MajorityClassifier().fit(x[train], y[train]).predict(x[test]))
    scaler = Standardizer().fit(x[train])
    model = NearestCentroid().fit(scaler.transform(x[train]), y[train])
    score = accuracy(y[test], model.predict(scaler.transform(x[test])))
    assert baseline == pytest.approx(0.647, abs=1e-3)      # 65% by always guessing "benign"
    assert score > baseline + 0.2


def test_feature_selection_before_splitting_leaks():
    x, y = pure_noise()                                    # nothing to learn: the truth is 50%
    leaky = cross_validated_accuracy(x, y, n_features=20, leak=True)
    honest = cross_validated_accuracy(x, y, n_features=20, leak=False)
    assert leaky > 0.8                                     # an impressive, entirely false, result
    assert 0.35 < honest < 0.65
