import numpy as np
import pytest

from ml_workflow_solutions import (group_split, roc_auc, stratified_split, threshold_for_precision,
                                   time_split)


def test_stratified_split_preserves_class_shares():
    y = np.array([1] * 20 + [0] * 180)                      # 10% positive
    train, test = stratified_split(y, test_fraction=0.25)
    assert len(test) == 50 and y[test].sum() == 5           # exactly 10% in the test set
    assert y[train].mean() == pytest.approx(0.1)
    assert set(train).isdisjoint(test) and len(train) + len(test) == 200


def test_time_split_never_trains_on_the_future():
    timestamps = np.array([5, 1, 9, 3, 7, 2, 8, 4, 6, 0])
    train, test = time_split(timestamps, test_fraction=0.3)
    assert sorted(timestamps[test]) == [7, 8, 9]
    assert timestamps[train].max() < timestamps[test].min()


def test_group_split_keeps_groups_together():
    groups = np.array(["u1", "u1", "u2", "u3", "u3", "u3", "u4", "u5", "u5", "u6"])
    train, test = group_split(groups, test_fraction=0.33)
    assert set(groups[train]).isdisjoint(groups[test])
    assert len(train) + len(test) == len(groups) and len(set(groups[test])) == 2


def test_roc_auc():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0     # perfect ranking
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0     # perfectly wrong
    assert roc_auc(y, np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5     # no information


def test_threshold_for_precision():
    y = np.array([0, 0, 1, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.9])
    assert threshold_for_precision(y, scores, 0.75) == 0.3      # flags 5, of which 4 are right
    assert threshold_for_precision(y, scores, 1.0) == 0.6
    assert threshold_for_precision(np.array([0, 0]), np.array([0.5, 0.9]), 0.5) is None
