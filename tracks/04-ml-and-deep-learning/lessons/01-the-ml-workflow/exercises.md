# Exercises: 4.1 The ML workflow

Solutions are in [ml_workflow_solutions.py](ml_workflow_solutions.py).

## 0. By hand

A classifier is run on 200 emails, 40 of which are spam. It flags 50 as spam, and 30 of those really are.

1. Fill in the four cells of the confusion table.
2. Compute accuracy, precision, recall and F1.
3. What does "always not spam" score on accuracy? Is the classifier better?

<details>
<summary>Answers</summary>

1. TP 30, FP 20, FN 10, TN 140.
2. Accuracy 170/200 = 85%. Precision 30/50 = 60%. Recall 30/40 = 75%. F1 = 2 × 0.6 × 0.75 / 1.35 ≈ 0.667.
3. 80%. The classifier's accuracy is only five points higher, but it finds three-quarters of the spam where the baseline finds none. Accuracy alone would badly undersell the difference.

</details>

## 1. Stratified split

Write `stratified_split(y, test_fraction, seed)` that keeps each class's proportion the same in both parts. Test it on labels with 10% positives. What can go wrong with a plain random split of 100 examples that contain 5 positives?

## 2. Time split

Write `time_split(timestamps, test_fraction)`: the most recent fraction of examples is the test set. Check that every training timestamp precedes every test timestamp. Name a feature that would leak the future in a "will this customer cancel next month?" problem.

## 3. Group split

Write `group_split(groups, test_fraction, seed)` so that all examples sharing a group value land on the same side. You are building an evaluation set for a RAG system from 50 documents chunked into 2,000 passages. What is the group, and what would a random split of passages measure instead?

<details>
<summary>Answer</summary>

The group is the source document. A random split of passages would put pieces of every document on both sides, so the score would measure performance on documents the system has already seen, not on new ones.

</details>

## 4. ROC AUC

Many classifiers output a score, and the threshold is a later choice. **ROC AUC** summarizes ranking quality without choosing one: it is the probability that a randomly chosen positive example scores higher than a randomly chosen negative. Write `roc_auc(y_true, scores)` by counting pairs directly, with ties counting half. What do 1.0, 0.5 and 0.0 mean?

## 5. Choose a threshold

Write `threshold_for_precision(y_true, scores, target)` returning the lowest threshold at which precision reaches the target, or `None`. Why the lowest? On which data must this threshold be chosen, and why not on the test set?

<details>
<summary>Answer</summary>

The lowest qualifying threshold flags the most examples, so it keeps recall as high as possible while meeting the precision requirement. Choose it on the validation set: the threshold is a tuned setting like any other, and choosing it on the test set would make the reported precision optimistic.

</details>

## 6. Find the leak

Each pipeline below has a leak. Name it and give the fix.

1. Compute TF-IDF vocabulary and weights over all documents, then split into train and test.
2. Deduplicate the training set. Leave the test set as collected.
3. For each customer, compute "average spend over all their orders" as a feature for predicting whether their *first* order will be returned.
4. Try 40 prompts on the 100-example test set and report the best prompt's score.
5. Fill missing values with the column mean computed over the whole dataset.

<details>
<summary>Answers</summary>

1. The vocabulary and document frequencies include test documents. Fit on training documents only.
2. Test examples that duplicate training examples remain. Deduplicate across the whole dataset before splitting.
3. The feature uses orders that happen after the prediction moment. Use only information available at prediction time.
4. Selecting on the test set makes its score optimistic. Select on a validation set and report on a separate, untouched test set.
5. The mean includes test rows. Compute it on the training set and apply it everywhere.

</details>

## 7. Stretch: the full loop on real data

On `sklearn.datasets.load_breast_cancer`, compare the majority baseline, nearest centroid and `sklearn.linear_model.LogisticRegression` using 5-fold cross-validation with standardization fitted inside each fold. Report accuracy, precision and recall for the malignant class, each with a confidence interval from lesson 3.9. Which model would you ship, and what would you tell the doctor about its errors?
