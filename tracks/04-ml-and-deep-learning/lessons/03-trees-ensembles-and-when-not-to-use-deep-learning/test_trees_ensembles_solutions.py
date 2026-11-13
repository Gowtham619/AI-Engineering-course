import numpy as np
import pytest

from trees_ensembles import DecisionTree, GradientBoosting, make_loans
from trees_ensembles_solutions import (best_depth, early_stopping_round, gini,
                                       permutation_importance, tree_rules)


def test_gini():
    assert gini(np.array([1, 1, 1])) == 0.0
    assert gini(np.array([0, 1])) == 0.5
    assert gini(np.array([0, 0, 0, 1])) == pytest.approx(0.375)
    assert gini(np.array([0, 1, 2])) == pytest.approx(2 / 3)


@pytest.fixture(scope="module")
def loans():
    x, y, names = make_loans(1500)
    return x[:900], y[:900], x[900:1200], y[900:1200], x[1200:], y[1200:], names


def test_tree_rules_are_readable(loans):
    x_train, y_train, *_, names = loans
    rules = tree_rules(DecisionTree(max_depth=2).fit(x_train, y_train), names)
    assert rules[0].startswith("if ") and rules[0].endswith(":")
    assert any(line.strip().startswith("predict") for line in rules)
    assert any("else:" in line for line in rules)


def test_permutation_importance_finds_the_real_features(loans):
    x_train, y_train, _, _, x_test, y_test, names = loans
    model = DecisionTree(max_depth=4).fit(x_train, y_train)
    drops = dict(zip(names, permutation_importance(model, x_test, y_test)))
    real = min(drops["debt_ratio"], drops["late_payments"])
    noise = max(abs(drops[n]) for n in names if n.startswith("noise"))
    assert real > 0.05 and noise < 0.02


def test_best_depth_is_moderate(loans):
    x_train, y_train, x_val, y_val, *_ = loans
    assert best_depth(x_train, y_train, x_val, y_val, depths=[1, 2, 3, 4, 8, 16]) in (2, 3, 4)


def test_early_stopping_picks_fewer_trees_than_trained(loans):
    x_train, y_train, x_val, y_val, *_ = loans
    model = GradientBoosting(n_trees=150, learning_rate=0.5).fit(x_train, y_train)
    stop = early_stopping_round(model, x_val, y_val)
    assert 1 <= stop < 150
