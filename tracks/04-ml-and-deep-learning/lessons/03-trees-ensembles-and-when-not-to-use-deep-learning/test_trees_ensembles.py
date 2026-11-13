import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier

from trees_ensembles import DecisionTree, GradientBoosting, RandomForest, best_split, make_loans

ONE_FEATURE = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])


def test_best_split_on_a_separable_feature():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert best_split(ONE_FEATURE, y, 2, np.array([0]), min_leaf=1) == (0, 3.5, 0.0)


def test_best_split_worked_example():
    # Labels 0 0 1 0 1 1. Cutting at 2.5 leaves [0, 0] (pure) and [1, 0, 1, 1]
    # (Gini 1 - 0.25^2 - 0.75^2 = 0.375); weighted: 4/6 * 0.375 = 0.25.
    y = np.array([0, 0, 1, 0, 1, 1])
    feature, threshold, impurity = best_split(ONE_FEATURE, y, 2, np.array([0]), min_leaf=1)
    assert (feature, threshold) == (0, 2.5) and impurity == pytest.approx(0.25)


def test_best_split_respects_min_leaf_and_constant_features():
    y = np.array([0, 0, 1, 0, 1, 1])
    assert best_split(ONE_FEATURE, y, 2, np.array([0]), min_leaf=3)[1] == 3.5
    assert best_split(np.ones((6, 1)), y, 2, np.array([0]), min_leaf=1) is None   # nowhere to cut


def test_regression_split_minimizes_variance():
    y = np.array([1.0, 1.1, 0.9, 5.0, 5.2, 4.8])
    assert best_split(ONE_FEATURE, y, None, np.array([0]), min_leaf=1)[1] == 3.5


@pytest.fixture(scope="module")
def loans():
    x, y, names = make_loans(1500)
    return x[:1200], y[:1200], x[1200:], y[1200:], names


def test_tree_recovers_the_rules_behind_the_data(loans):
    x_train, y_train, _, _, names = loans
    tree = DecisionTree(max_depth=2).fit(x_train, y_train)
    used = {names[tree.root_.feature], names[tree.root_.left.feature], names[tree.root_.right.feature]}
    assert used <= {"debt_ratio", "late_payments", "income"}       # never the noise columns
    assert names[tree.root_.feature] in ("debt_ratio", "late_payments")


def test_tree_needs_no_feature_scaling(loans):
    x_train, y_train, x_test, y_test, _ = loans
    plain = DecisionTree(max_depth=4).fit(x_train, y_train).predict(x_test)
    rescaled = DecisionTree(max_depth=4).fit(x_train * 1000 - 7, y_train).predict(x_test * 1000 - 7)
    assert np.array_equal(plain, rescaled)


def test_deeper_trees_memorize_the_training_set_and_generalize_worse(loans):
    x_train, y_train, x_test, y_test, _ = loans
    shallow = DecisionTree(max_depth=4).fit(x_train, y_train)
    deep = DecisionTree(max_depth=25).fit(x_train, y_train)
    accuracy = lambda model, x, y: float(np.mean(model.predict(x) == y))
    assert accuracy(deep, x_train, y_train) == 1.0                  # fits even the 5% label noise
    assert accuracy(shallow, x_train, y_train) < 0.97
    assert accuracy(shallow, x_test, y_test) > accuracy(deep, x_test, y_test)
    assert deep.n_leaves() > 5 * shallow.n_leaves() and shallow.depth() == 4


def test_tree_matches_scikit_learn_on_real_data():
    data = load_breast_cancer()
    x_train, y_train, x_test, y_test = data.data[:400], data.target[:400], data.data[400:], data.target[400:]
    ours = DecisionTree(max_depth=3).fit(x_train, y_train)
    theirs = DecisionTreeClassifier(max_depth=3, random_state=0).fit(x_train, y_train)
    assert np.mean(ours.predict(x_train) == y_train) == pytest.approx(theirs.score(x_train, y_train))
    assert np.mean(ours.predict(x_test) == y_test) == pytest.approx(theirs.score(x_test, y_test), abs=0.02)


def test_regression_tree_fits_a_step_function():
    x = np.linspace(0, 10, 200)[:, None]
    y = np.where(x[:, 0] < 4, 1.0, 3.0)
    tree = DecisionTree(max_depth=1, classification=False).fit(x, y)
    assert np.allclose(tree.predict(x), y) and tree.n_leaves() == 2


def test_forest_beats_a_single_deep_tree(loans):
    x_train, y_train, x_test, y_test, _ = loans
    deep = np.mean(DecisionTree(max_depth=25).fit(x_train, y_train).predict(x_test) == y_test)
    forest = RandomForest(n_trees=25, max_depth=25).fit(x_train, y_train)
    assert np.mean(forest.predict(x_test) == y_test) > deep + 0.01
    assert np.allclose(forest.predict_proba(x_test).sum(axis=1), 1.0)


def test_boosting_improves_round_by_round(loans):
    x_train, y_train, x_test, y_test, _ = loans
    model = GradientBoosting(n_trees=60).fit(x_train, y_train)
    assert model.losses[-1] < 0.4 * model.losses[0]
    assert all(b < a for a, b in zip(model.losses, model.losses[1:]))     # every tree helps on the training set
    accuracies = [np.mean(model.predict(x_test, n) == y_test) for n in (1, 10, 60)]
    assert accuracies[0] < accuracies[1] <= accuracies[2] + 0.01
    assert accuracies[2] > 0.93
