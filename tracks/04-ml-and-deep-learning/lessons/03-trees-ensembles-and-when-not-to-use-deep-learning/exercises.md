# Exercises: 4.3 Trees, ensembles and when not to use deep learning

Solutions are in [trees_ensembles_solutions.py](trees_ensembles_solutions.py).

## 0. By hand

Write `gini(labels)`. Then, on paper: ten rows have a feature `x` with values 1 to 10 and labels

```
x:      1  2  3  4  5  6  7  8  9  10
label:  0  0  0  1  0  1  1  1  1  1
```

1. What is the Gini impurity of the whole group?
2. Compute the weighted impurity for cuts at 3.5, 4.5 and 5.5. Which is best?
3. After the best split, which side still needs splitting?

<details>
<summary>Answers</summary>

1. Four 0s and six 1s: `1 − (0.4² + 0.6²) = 0.48`.
2. At 3.5: left `0 0 0` (0), right `1 0 1 1 1 1 1` (`1 − (1/7)² − (6/7)² = 0.245`); weighted `0.7 × 0.245 = 0.171`. At 4.5: left `0 0 0 1` (0.375), right `0 1 1 1 1 1` (0.278); weighted `0.4 × 0.375 + 0.6 × 0.278 = 0.317`. At 5.5: left `0 0 0 1 0` (0.32), right all 1s (0); weighted `0.5 × 0.32 = 0.16`. The cut at 5.5 is best.
3. The left side, which still contains one 1 among four 0s.

</details>

## 1. Print the rules

Write `tree_rules(tree, feature_names)` returning the tree as indented `if … <= …:` / `else:` / `predict …` lines. Print the rules of a depth-2 tree trained on the loan data. Do they match the rule that generated the data? Train on fewer rows and print again: does any branch split on a noise column, and why would it?

<details>
<summary>Answer</summary>

With enough data the tree recovers thresholds very close to 0.4 and 3. With less data, a nearly pure node may still be split, and when no real feature helps, the best available split is whichever noise column happens to separate the few remaining odd rows. That is overfitting at the scale of a single node, and it is what `min_leaf` and depth limits prevent.

</details>

## 2. Permutation importance

Write `permutation_importance(model, x, y)`: for each feature, shuffle that column, and measure how much accuracy drops. Run it on a depth-4 tree for the loan data. Which features matter, and which score near zero? Compare with what you know about how the label was generated. Why is this more trustworthy when computed on test data than on training data?

## 3. Choose the depth

Write `best_depth(x_train, y_train, x_val, y_val, depths)` returning the depth with the best validation accuracy. Plot training and validation accuracy against depth from 1 to 20. Describe the two curves. This picture is the subject of lesson 4.4.

## 4. Early stopping

Write `early_stopping_round(model, x_val, y_val, patience)`: the number of trees after which validation loss last improved, stopping the search once `patience` rounds pass without improvement. Train a `GradientBoosting` model with 150 trees and a learning rate of 0.5, and plot training and validation loss per round. Where do they diverge?

## 5. Break the neural network

In the lesson's comparison, the neural network on raw features scored below the majority baseline. Reproduce it, then find the single preprocessing step that fixes it. Explain, using lesson 3.8, what unscaled inputs do to gradient descent, and why the trees were unaffected.

<details>
<summary>Answer</summary>

Standardizing the inputs. Income is in the tens of thousands and debt ratio is below 1, so the loss surface is extremely stretched: any learning rate small enough for the income direction is far too small for the others, and the large inputs saturate the activations. Trees only compare a feature's values with a threshold, so its scale is irrelevant.

</details>

## 6. Trees do not extrapolate

Fit a regression tree and a linear regression to `y = 2x + 1` for `x` between 0 and 10. Predict at `x = 20` with both. What does each give, and why? Name a real forecasting problem where this matters.

<details>
<summary>Answer</summary>

Linear regression gives 41. The tree gives about 21, the value of its right-most leaf, because every `x` beyond the training range falls into the last leaf. Any problem with a trend that continues beyond the observed range, such as growth in demand, will be flattened by a tree model.

</details>

## 7. Stretch: the real libraries

Train `sklearn.ensemble.HistGradientBoostingClassifier` on the loan data and on `load_breast_cancer`, with early stopping. Compare accuracy and training time with the lesson's `GradientBoosting`. If you have XGBoost or LightGBM installed, add one of them.
