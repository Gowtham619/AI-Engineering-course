# 4.3 Trees, ensembles and when not to use deep learning

**Time:** about 3.5 hours. **Prerequisites:** 4.1, 4.2, 2.5.

**After this lesson you can:**

- Explain how a decision tree chooses its splits
- Describe how random forests and gradient boosting each improve on a single tree
- Say why tree ensembles usually beat neural networks on tabular data
- Decide between a tree model, a linear model, a neural network and an LLM for a given problem

## Why it matters

An AI engineer's most valuable judgment is knowing when *not* to use the fashionable tool. A large share of real business problems are tabular: rows of customers, transactions or sensor readings, with columns of mixed types and scales. On such data, gradient-boosted trees remain the strongest general method, they train in seconds on a laptop, and they need almost no preprocessing. Reaching for a neural network, or an LLM, on a churn-prediction table is slower, more expensive and usually less accurate.

Interviewers ask about this precisely because enthusiasm for deep learning makes people forget it.

## Concept

### A decision tree

A decision tree predicts by asking a sequence of yes/no questions about single features:

```
if late_payments <= 2.5:
    if debt_ratio <= 0.4:
        predict: no default
    else:
        ...
else:
    predict: default
```

Each question splits the data in two. A **leaf** predicts the majority class of the training rows that reach it, or their average for regression.

### Choosing a split

A good question separates the classes. **Gini impurity** measures how mixed a group is: the chance that two rows drawn at random from it have different labels.

```
gini = 1 − Σ (share of each class)²
```

| Group | Gini |
|---|---|
| All one class | 0 |
| 50/50 | 0.5 |
| 75/25 | 0.375 |

To split a node, try every feature and every threshold between consecutive values, and keep the one with the lowest size-weighted impurity of the two resulting groups.

Worked example, one feature with values 1 to 6 and labels `0 0 1 0 1 1`:

| Cut at | Left | Right | Weighted Gini |
|---|---|---|---|
| 1.5 | `0` | `0 1 0 1 1` | 5/6 × 0.48 = 0.40 |
| 2.5 | `0 0` | `1 0 1 1` | 4/6 × 0.375 = **0.25** |
| 3.5 | `0 0 1` | `0 1 1` | 0.444 |
| 4.5 | `0 0 1 0` | `1 1` | 4/6 × 0.375 = 0.25 |

The cut at 2.5 wins (the tie with 4.5 goes to the first found). Then repeat inside each group, **recursively**, until a stopping rule: maximum depth, minimum rows per leaf, or a pure node. The algorithm is **greedy**: it takes the best split now and never reconsiders.

### What makes trees different

- **No scaling needed.** A split depends only on the ordering of a feature's values. Multiplying a column by 1,000 changes nothing.
- **Non-linear and interaction-aware.** "Debt ratio above 0.4 *and* income below 50,000" is two nested questions. A linear model cannot express it without hand-built features.
- **Irrelevant features are mostly ignored**, because they never give the best split.
- **Readable**, when shallow.

And the weakness: **a single tree overfits badly.** Given enough depth it carves out a leaf for every training row, noise included, and reaches 100% training accuracy.

### Random forest: average many trees

Train many deep trees, each made different in two ways:

1. **Bagging**: each tree sees a bootstrap sample of the rows, drawn with replacement.
2. **Feature subsampling**: each split may choose only from a random subset of the features.

Each tree overfits, but differently. Averaging their votes cancels the individual errors while keeping what they agree on. This is variance reduction, the subject of the next lesson. Forests are robust and need almost no tuning.

### Gradient boosting: add trees that fix mistakes

Boosting builds trees **in sequence**. Each new tree is small and is trained to correct the errors of the model so far:

1. Start with a constant prediction, the base rate.
2. Compute the **residuals**: for each row, the true label minus the current predicted probability.
3. Fit a shallow regression tree to the residuals.
4. Add a fraction of it, the **learning rate**, to the model.
5. Repeat.

The residual `y − p` is exactly the negative gradient of the log loss with respect to the model's score, the same "prediction minus target" as in lesson 4.2. So boosting **is gradient descent**, where each step is a tree instead of a change to a weight vector. That is where the name comes from.

A forest reduces overfitting by averaging; boosting reduces *underfitting* by adding capacity where the errors are. Boosting usually reaches the highest accuracy, and it can overfit if run for too many rounds, so it is stopped early using a validation set.

### The comparison

A synthetic loan-default table: 3,000 rows, features on wildly different scales (income in tens of thousands, a ratio between 0 and 1), four irrelevant columns, a label that depends on thresholds and a combination of features, and 5% of labels flipped at random. The best any model can do is therefore about 95%.

```
loan default, 600 test rows; 5% of labels are noise, so 95% is the ceiling
  always predict the majority class      71.7%
  logistic regression (scaled)           81.3%
  neural network, raw features           61.0%
  neural network, scaled features        92.8%
  one decision tree, depth 4             94.7%
  one decision tree, depth 20            91.3%
  random forest, 50 trees                95.2%
  gradient boosting, 100 trees           95.0%
```

Read it line by line:

- **Logistic regression** is stuck at 81%. The rule involves a threshold and an "and"; a straight boundary cannot express it.
- **The neural network on raw features** is *worse than guessing the majority class*. Unscaled inputs wreck its training. Scaled, it reaches 93%, respectable but below the trees, and it took the most tuning-sensitive route to get there.
- **A depth-4 tree** nearly reaches the ceiling, and its first two questions are the true rule: debt ratio at 0.397, then late payments at 2.5. The data-generating thresholds were 0.4 and 3.
- **A depth-20 tree** scores 100% on the training set and 91% on the test set. It memorized the flipped labels.
- **The forest and boosting** sit at the ceiling. The forest's trees are just as deep as the overfit one; averaging is what rescued them.

### Choosing a model

| Data | Start with |
|---|---|
| Tabular, mixed features, up to millions of rows | Gradient-boosted trees |
| Few features, need to explain every prediction | Linear or logistic regression, or a shallow tree |
| Images, audio | Convolutional networks or transformers (lesson 4.8) |
| Text classification with labelled data | Embeddings plus logistic regression, then fine-tuning if needed |
| Text requiring understanding, generation or reasoning | An LLM |
| Very little data | The simplest model that works; or an LLM with examples in the prompt |

Deep learning wins on **unstructured, high-dimensional data** with spatial or sequential structure: pixels, audio, text. There a network learns the features. Tabular columns are already meaningful features, there are few of them, and their interactions are irregular and threshold-like, which is exactly what trees are built for.

Also weigh cost. A boosted model answers in microseconds on a CPU and costs nothing per prediction. An LLM call costs money and hundreds of milliseconds. Using one to classify rows of a table is rarely justified.

## Build it from scratch

[trees_ensembles.py](trees_ensembles.py), tested in [test_trees_ensembles.py](test_trees_ensembles.py). Run it for the comparison above:

```bash
uv run python "tracks/04-ml-and-deep-learning/lessons/03-trees-ensembles-and-when-not-to-use-deep-learning/trees_ensembles.py"
```

The heart is `best_split`. For one feature it sorts the rows once and uses running totals, so every candidate threshold's impurity comes from a subtraction instead of a recount:

```python
counts = np.cumsum(np.eye(n_classes)[ys], axis=0)          # class counts to the left of each cut
left, right = counts[:-1], counts[-1] - counts[:-1]
impurity_left = 1 - ((left / n_left[:, None]) ** 2).sum(axis=1)
impurity_right = 1 - ((right / n_right[:, None]) ** 2).sum(axis=1)
weighted = (n_left * impurity_left + n_right * impurity_right) / n
```

That is lesson 2.1's prefix-sum idea, turning an O(n²) scan into O(n log n).

Boosting is short once the tree exists:

```python
score = np.full(len(y), self.initial_)
for _ in range(self.n_trees):
    p = self._sigmoid(score)
    tree = DecisionTree(self.max_depth, classification=False).fit(x, y - p)   # fit the residuals
    score += self.learning_rate * tree.predict(x)
```

The tests state the lesson's claims as assertions: rescaling every feature leaves a tree's predictions identical; a depth-25 tree reaches exactly 100% training accuracy and generalizes worse than a depth-4 one; a forest of equally deep trees beats the single one; boosting's training loss falls with every tree. One test checks the implementation against `sklearn.tree.DecisionTreeClassifier` on real tumour data, where the two trees reach the same accuracy.

## In production

- **XGBoost, LightGBM and CatBoost** are the production gradient-boosting libraries; `sklearn.ensemble.HistGradientBoostingClassifier` is a good built-in. They add regularization, histogram-based split finding, native handling of missing values and categorical features, and GPU training. They are far faster than this lesson's version.
- Use **early stopping** on a validation set to choose the number of trees.
- **Feature importance** from trees is easy to get and easy to misread; permutation importance (exercise 2) is more trustworthy, and SHAP values explain individual predictions.
- A tree model is a strong **baseline to beat** before any deep-learning proposal for tabular data is approved.
- Trees can use embeddings as input features, and LLM outputs can become features too. The approaches combine.
- Trees do not extrapolate: outside the range of the training data, a tree predicts the value of its nearest leaf.

## Pitfalls

- **Unlimited depth on a single tree.** Perfect training accuracy, poor generalization.
- **Too many boosting rounds** with no early stopping.
- **Evaluating on the training set**, where a deep tree always looks perfect.
- **Trusting built-in feature importance** for correlated or high-cardinality features.
- **Expecting extrapolation**, such as forecasting a trend beyond the observed range.
- **Using a neural network on a small table** because it is the default tool.
- **Leakage through features** (lesson 4.1). Trees are very good at finding a leaked column.
- **One-hot encoding a column with thousands of categories.** Use a library with native categorical support.

## Exercises

See [exercises.md](exercises.md). Solutions: [trees_ensembles_solutions.py](trees_ensembles_solutions.py).

## Quiz

1. What is the Gini impurity of a group that is 75% one class and 25% another?
2. Why do trees not need feature scaling?
3. What is a single deep tree's main weakness?
4. What two sources of randomness make a random forest's trees differ?
5. What does each new tree in gradient boosting learn to predict?
6. Why do tree ensembles usually beat neural networks on tabular data?

<details>
<summary>Answers</summary>

1. `1 − (0.75² + 0.25²) = 0.375`.
2. Splits depend only on the order of a feature's values, which rescaling does not change.
3. It overfits: with enough depth it memorizes the training data, noise included.
4. Each tree trains on a bootstrap sample of rows, and each split considers a random subset of features.
5. The residual errors of the model built so far, which are the negative gradient of the loss.
6. Columns are already meaningful features with irregular, threshold-like interactions, which trees capture directly, and trees are insensitive to scale and irrelevant features; networks excel when features must be learned from raw, structured input.

</details>

## Interview questions

1. **How does a decision tree decide where to split?** Greedy search over features and thresholds for the largest reduction in impurity (Gini or entropy for classification, variance for regression), applied recursively with stopping rules.
2. **Random forest versus gradient boosting.** Parallel, independent deep trees averaged to reduce variance, versus sequential shallow trees each correcting the last to reduce bias; boosting is usually more accurate and needs more care.
3. **Why is it called gradient boosting?** Each tree fits the negative gradient of the loss with respect to the current predictions, so adding trees is gradient descent in function space.
4. **You are asked to predict customer churn from a table of account data. What do you use?** A gradient-boosted tree model with a time-based split, a logistic-regression baseline, and attention to leakage; not a neural network or an LLM, and say why.
5. **When would you choose a neural network over boosted trees?** Unstructured inputs such as text, images and audio; very large datasets with learnable structure; multi-modal inputs; or when the model must be differentiable as part of a larger system.
6. **How do you stop a tree model overfitting?** Limit depth and leaf size, subsample rows and features, shrink with a learning rate, stop early on validation loss, and regularize leaf values.
