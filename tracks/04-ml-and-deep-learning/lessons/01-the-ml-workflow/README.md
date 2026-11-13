# 4.1 The ML workflow

**Time:** about 3 hours. **Prerequisites:** 1.8, 1.9, 3.9.

**After this lesson you can:**

- Split data into training, validation and test sets, and say what each is for
- Establish a baseline before building anything
- Choose a metric that matches the problem, and compute it
- Recognise and prevent data leakage

## Why it matters

Most failed machine learning projects do not fail because of the model. They fail because the evaluation was wrong: the test data leaked into training, the metric did not reflect the goal, or nobody checked what a trivial solution would score. A model that reports 95% and delivers 60% in production is worse than no model, because people trust it.

Everything in this lesson applies unchanged to LLM systems. A prompt tuned against its own test set, an evaluation set that overlaps the fine-tuning data, and a RAG benchmark whose questions were written from the same chunks that are retrieved are all the leakage described here.

## Concept

### The setup

Supervised learning: you have examples, each with **features** `x` and a **label** `y`, and you want a function that predicts `y` from `x` for examples it has never seen. "Never seen" is the whole point. Performance on the training data is easy and worthless; a model can simply memorize it.

### Three sets, three jobs

| Set | Used for | How often you look at it |
|---|---|---|
| **Training** | Fitting the model's parameters | Constantly |
| **Validation** | Choosing between models, settings and prompts | Many times |
| **Test** | Estimating real-world performance, once you have finished choosing | Once |

Why three and not two? Every time you use a set to make a choice, you fit to it a little. After fifty rounds of "try something, check the validation score, keep the best", the validation score is optimistic: you have selected the variant that happened to suit those particular examples. The test set stays clean because it was never used to decide anything.

A common split is 70/15/15. With little data, use **k-fold cross-validation** in place of a fixed validation set: split the data into `k` parts, train `k` times, each time holding out a different part, and average. Every example is used for validation exactly once.

### How to split

Random shuffling is the default, and it is wrong whenever examples are not independent.

| Situation | Split by | Why |
|---|---|---|
| Rare classes | **Stratified**: same class shares in each set | A random split can leave a set with almost no positives |
| Data that changes over time | **Time**: train on the past, test on the future | Otherwise the model predicts the past using the future |
| Several examples per user, document or patient | **Group**: all of a group on one side | Otherwise the model recognises the group, not the pattern |

The group case is the one most often missed with text. If one document yields twenty chunks and they are shuffled across training and test, the model is tested on documents it has already seen.

### Baselines first

Before any model, measure what a trivial rule achieves:

- **Majority class**: always predict the most common label.
- **A simple model**: nearest centroid, logistic regression, a handful of rules.
- For LLM work: the simplest prompt, or the cheapest model.

On the dataset below, always answering "benign" scores 65%. A model reporting 70% has learned very little. Without the baseline, 70% sounds respectable.

### Metrics

For a binary problem, every prediction falls into one of four cells:

| | Predicted positive | Predicted negative |
|---|---|---|
| **Actually positive** | True positive (TP) | False negative (FN) |
| **Actually negative** | False positive (FP) | True negative (TN) |

| Metric | Formula | Question it answers |
|---|---|---|
| Accuracy | (TP + TN) / all | How often is it right? |
| Precision | TP / (TP + FP) | When it says positive, how often is that true? |
| Recall | TP / (TP + FN) | Of the real positives, how many did it find? |
| F1 | Harmonic mean of the two | One number that is low if either is low |

**Accuracy misleads when classes are imbalanced.** If 5% of transactions are fraudulent, a model that never flags anything is 95% accurate and catches no fraud: recall of zero.

Precision and recall pull against each other. Flag more, and recall rises while precision falls. Which matters more is a product decision, not a technical one: a spam filter needs high precision, because losing a real email is costly; a cancer screen needs high recall, because missing a case is worse than a false alarm. Lesson 3.5's base-rate example is the same trade-off.

For more than two classes, the **confusion matrix** shows which classes are mistaken for which. It tells you far more than a single number.

### Data leakage

**Leakage** is any way information from outside the training set, especially from the test set or from the label itself, reaches the model during training. The result is a score that cannot be reproduced on new data.

The common forms:

1. **Preprocessing fitted on all the data.** Computing a mean, a vocabulary, a scaler or a selected feature set using the whole dataset before splitting. The test set has already shaped the model.
2. **Duplicates across the split.** The same or nearly the same example in training and test.
3. **A feature that encodes the answer.** A "date of cancellation" column when predicting churn.
4. **Time travel.** Features computed from events after the moment of prediction.
5. **Repeated tuning on the test set.**

The rule that prevents the first, and most common, kind: **split first, then fit everything on the training set only**, including scalers, tokenizer vocabularies, feature selection and imputation values, and apply those fitted transformations to validation and test data.

### A demonstration with pure noise

Make 100 examples with 5,000 features of random numbers and random labels. There is nothing to learn; any honest evaluation must give about 50%.

Now do what many tutorials do: select the 20 features most correlated with the label using the whole dataset, then cross-validate a classifier on those features.

```
Random features, random labels: the true accuracy of any model is 50%.
  features chosen on all the data (leak):   90%
  features chosen inside each fold (honest): 53%
```

Ninety percent accuracy on noise. With 5,000 random features, some correlate with the labels by chance. Choosing them while looking at the validation labels guarantees they will "work" on the validation examples. Doing the selection inside each fold, using the training portion only, gives the truth.

Nothing in the leaky pipeline looks wrong. There is no error and no warning, and the number is excellent. That is what makes leakage dangerous.

## Build it from scratch

[ml_workflow.py](ml_workflow.py), tested in [test_ml_workflow.py](test_ml_workflow.py). Run it for the demonstration above:

```bash
uv run python tracks/04-ml-and-deep-learning/lessons/01-the-ml-workflow/ml_workflow.py
```

The difference between the two pipelines is one line: where the feature selection happens.

```python
if leak:
    chosen_everywhere = top_correlated_features(x, y, n_features)        # sees every label
for train, val in k_fold_indices(len(y), k, seed):
    chosen = chosen_everywhere if leak else top_correlated_features(x[train], y[train], n_features)
```

`Standardizer` follows the fit-then-transform pattern that prevents this kind of leak. `fit` learns the mean and standard deviation; `transform` applies them:

```python
scaler = Standardizer().fit(x[train])       # statistics from training data only
x_train = scaler.transform(x[train])
x_test = scaler.transform(x[test])          # the same numbers, applied to new data
```

The test on a real dataset, 569 breast-tumour records labelled malignant or benign, shows the baseline discipline: always guessing the majority class scores 64.7%, and a nearest-centroid model has to clear that by a wide margin before it means anything.

## In production

- `sklearn.model_selection` provides `train_test_split`, `StratifiedKFold`, `GroupKFold` and `TimeSeriesSplit`. `sklearn.pipeline.Pipeline` bundles preprocessing with the model so that cross-validation fits the preprocessing inside each fold automatically, which removes the leak above by construction.
- `sklearn.metrics` has every metric here, plus `classification_report`.
- **For LLM evaluation sets**: deduplicate against any fine-tuning data, split by source document, hold a set back that you never tune prompts on, and assume public benchmarks may be in the model's training data.
- Report metrics with confidence intervals (lesson 3.9).
- Monitor after deployment. Real inputs drift away from the test set over time (lesson 14.7).

## Pitfalls

- **Evaluating on training data.**
- **Fitting scalers, vocabularies or feature selection before splitting.**
- **Random splits for time-ordered or grouped data.**
- **Accuracy on imbalanced classes.**
- **No baseline.**
- **Tuning on the test set**, including by repeatedly peeking.
- **A test set that does not resemble production.**
- **Reporting the best of many runs** as the result.
- **Duplicates.** Deduplicate before splitting, as lesson 1.9 said.

## Exercises

See [exercises.md](exercises.md). Solutions: [ml_workflow_solutions.py](ml_workflow_solutions.py).

## Quiz

1. Why is a separate test set needed when you already have a validation set?
2. A dataset has 2% positives. What accuracy does "always negative" get, and what is its recall?
3. When should you split by group instead of at random?
4. Which metric matters most for a filter that must never block a legitimate message?
5. What is wrong with standardizing the whole dataset and then splitting?
6. How did a classifier reach 90% on random labels?

<details>
<summary>Answers</summary>

1. Choices made using the validation set make its score optimistic; the test set, used once, gives an unbiased estimate.
2. 98% accuracy and 0% recall.
3. When several examples come from the same source, such as a user or a document, and the model could recognise the source.
4. Precision: of the messages it blocks, nearly all must really be unwanted.
5. The mean and standard deviation include the test data, so information from the test set has leaked into training.
6. Features were selected using all the labels, including the validation labels, before cross-validation, so chance correlations were guaranteed to hold on the validation data.

</details>

## Interview questions

1. **Walk me through how you would evaluate a new model.** Define the metric from the product goal, split appropriately, establish baselines, fit preprocessing on training data only, tune on validation, test once, report with uncertainty, analyse errors.
2. **What is data leakage? Give examples.** Preprocessing on all data, duplicates across splits, target-encoding features, temporal leakage, test-set tuning; and how each is prevented.
3. **Precision or recall?** It depends on the relative cost of false positives and false negatives; give an example of each and mention moving the threshold.
4. **Your model has 99% accuracy. Are you done?** Check the class balance and the baseline, look at precision and recall per class, look for leakage, and inspect the errors.
5. **How would you split a dataset of support conversations for evaluation?** By customer or conversation, respecting time if behaviour changes, stratified by category, deduplicated.
6. **How does this apply to evaluating an LLM application?** Hold-out sets not used for prompt tuning, no overlap with fine-tuning or few-shot examples, splits by source document, baselines from simpler prompts or models, and suspicion of benchmark contamination.
