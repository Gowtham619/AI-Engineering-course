# Exercises: 4.2 Linear and logistic regression

Solutions are in [linear_logistic_solutions.py](linear_logistic_solutions.py).

## 0. By hand

A logistic model has weights `w = [2, −1]` and bias `b = 0.5`.

1. Compute the logit and the probability for `x = [1, 1]`. (`e⁻¹·⁵ ≈ 0.223`.)
2. The true label is 1. What is the loss for this example? (`ln 0.818 ≈ −0.201`.)
3. What is the gradient of that loss with respect to each weight and the bias?
4. After one gradient step with learning rate 0.1, what are the new weights? Did the probability for this example go up?

<details>
<summary>Answers</summary>

1. Logit `2 − 1 + 0.5 = 1.5`; probability `1 / (1 + 0.223) ≈ 0.818`.
2. `−ln(0.818) ≈ 0.201`.
3. The error is `p − y = −0.182`. Gradient for `w`: `−0.182 × [1, 1] = [−0.182, −0.182]`; for `b`: `−0.182`.
4. `w = [2.018, −0.982]`, `b = 0.518`. The new logit is `1.555`, so the probability rose to about 0.826, towards the correct label.

</details>

## 1. Ridge regression

Write `ridge_exact(x, y, l2)` returning the weights and bias that minimize squared error plus `l2 × Σw²`, without penalizing the bias. Centre `x` and `y` first so the bias drops out, then solve `(XᵀX + l2·I) w = Xᵀy`. Check it against `sklearn.linear_model.Ridge`.

## 2. Fit a curve with a linear model

Write `polynomial_features(x, degree)` returning columns `x, x², …`. Fit `y = x² − 1` with plain linear regression on the raw `x`, then on the degree-2 features. Why is the second model still called linear?

<details>
<summary>Answer</summary>

It is linear in its *weights*: the prediction is a weighted sum of the features, and the features happen to be powers of `x`. "Linear model" describes how the parameters enter, not the shape of the fitted curve. This is the basic idea of feature engineering, and a neural network's hidden layers can be seen as learning such features automatically.

</details>

## 3. R squared

Write `r_squared(y_true, y_pred)`: one minus the ratio of the model's squared error to the squared error of always predicting the mean. What do values of 1, 0 and a negative number mean?

## 4. One versus rest

Before softmax regression, multi-class problems were solved with several binary classifiers. Write `OneVsRest`: train one logistic regression per class to answer "is it this class or not?", and predict the class whose model gives the highest probability. Compare its accuracy on digits with softmax regression's. Why might the ten separate models' probabilities not sum to 1?

<details>
<summary>Answer</summary>

Each model is trained independently and knows nothing about the others, so nothing forces their outputs to be consistent. Softmax regression trains all classes jointly and normalizes across them, which gives a proper distribution.

</details>

## 5. Draw the boundary

For a two-feature logistic model, write `decision_boundary_x2(w, b, x1)` returning the `x2` at which the probability is exactly 0.5. Generate two clusters of 2D points, fit the lesson's `LogisticRegression`, and plot the points with the boundary line. Then try it on XOR-like data and describe what happens.

## 6. Watch the learning rate

Train the lesson's `LinearRegression` by gradient descent on the diabetes data *without* standardizing, with learning rates 0.01, 0.1 and 1. Then standardize and repeat. Plot the loss curves. Relate what you see to lesson 3.8's stretched bowl.

## 7. Stretch: a classifier on embeddings

Use lesson 3.5's `NaiveBayes` messages or lesson 1.9's tickets, extended to at least 60 examples in two or three classes. Represent each text as a vector, either with word counts or, if you have an API key, with an embedding model. Train `SoftmaxRegression` on the vectors and report cross-validated accuracy against a majority baseline.
