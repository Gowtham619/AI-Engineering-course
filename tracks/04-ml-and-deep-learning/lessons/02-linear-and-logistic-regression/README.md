# 4.2 Linear and logistic regression

**Time:** about 3.5 hours. **Prerequisites:** 3.3, 3.8, 4.1.

**After this lesson you can:**

- Fit a linear regression exactly and by gradient descent
- Explain logistic regression as a linear model passed through a sigmoid
- Extend it to many classes with softmax
- Recognise these models as the first and last layers of every neural network

## Why it matters

These are the simplest models that learn from data, and they are the right first thing to try on almost any problem: fast, hard to get wrong, and easy to interpret. They are also the template for everything after them. A neural network is a stack of linear models with non-linearities between them. The final layer of a classifier, and of a language model choosing its next token, is softmax regression exactly as written in this lesson. The training loop here, predict, measure the loss, compute the gradient, step, is the loop that trains GPT.

## Concept

### Linear regression

Predict a number as a weighted sum of the features plus a bias:

```
ŷ = x · w + b
```

Each weight says how much the prediction changes when its feature increases by one unit, holding the others fixed. The **loss** is the mean squared error:

```
loss = mean( (ŷ − y)² )
```

Squaring makes all errors positive and punishes large ones much more than small ones.

There are two ways to find the weights.

**Exactly.** For squared error there is a formula for the best weights; no iteration is needed. `np.linalg.lstsq` computes it.

**By gradient descent.** From lesson 3.3's exercise, the gradient is

```
∂loss/∂w = (2 / n) · xᵀ (ŷ − y)
```

Start from zero weights and repeatedly step against the gradient. It arrives at the same answer, more slowly. The reason to learn it this way is that almost no other model has a formula, and every one of them can be trained by gradient descent.

### Standardize first

Gradient descent struggles when features have very different scales, because the loss surface is then stretched like lesson 3.8's bowl. Subtract each feature's mean and divide by its standard deviation, using the training set's statistics (lesson 4.1). It also makes the weights comparable: a larger weight then means a more influential feature.

### Logistic regression

For a yes/no label, a prediction should be a probability, between 0 and 1. A linear model's output can be any number. So pass it through the **sigmoid**, which squashes any number into that range:

```
p = sigmoid(x · w + b)        sigmoid(z) = 1 / (1 + e⁻ᶻ)
```

The quantity `x · w + b` is called the **logit**. A logit of 0 gives probability 0.5; large positive logits approach 1; large negative ones approach 0.

The loss is **cross-entropy** (lesson 3.7), which for a binary label is

```
loss = −mean( y · log(p) + (1 − y) · log(1 − p) )
```

When the true label is 1, only the first term is active and the loss is `−log(p)`: small if `p` is near 1, enormous if `p` is near 0.

The gradient turns out to have the same form as linear regression's:

```
∂loss/∂w = (1 / n) · xᵀ (p − y)
```

Prediction minus target, times the input. This is the binary case of the "probabilities minus one-hot" result from lesson 3.4.

**Two useful sanity checks.** With all weights zero, every prediction is 0.5, so the initial loss must be `ln 2 ≈ 0.693`. And despite the name, logistic regression is a **classifier**; the "regression" refers to fitting the logit.

**The decision boundary is a straight line** (a flat plane in more dimensions): the set of points where the logit is zero. Logistic regression can only separate classes that a straight boundary can separate. It cannot learn XOR, as lesson 3.4 showed.

**The threshold is a separate choice.** The model outputs a probability; turning it into a decision means picking a threshold. 0.5 is a default, not a law. Raising it trades recall for precision (lesson 4.1).

### Softmax regression

For more than two classes, give each class its own weight vector, producing one logit per class, and turn the logits into probabilities with **softmax** (lesson 3.6):

```
logits = x W + b              W: (features, classes)
p = softmax(logits)
loss = −mean( log p[correct class] )
gradient at the logits = p − one_hot(y)
```

With zero weights the prediction is uniform, so the initial loss is `ln(number of classes)`: `ln 10 ≈ 2.303` for digits.

Now look at what this is. A language model's last step takes a vector describing the context, multiplies it by a matrix with one row per vocabulary token to get a logit per token, and applies softmax. That is softmax regression with 100,000 classes. Everything before it in the network exists to produce a better input vector for this final layer.

### Regularization

A model with many features can fit noise. **L2 regularization** adds a penalty proportional to the sum of squared weights, which keeps weights small unless the data strongly supports them. In the gradient it appears as an extra term, `l2 × w`: the weight decay of lesson 3.8. Linear regression with this penalty is called **ridge regression**. Lesson 4.4 covers the idea in depth.

## Build it from scratch

[linear_logistic.py](linear_logistic.py), tested in [test_linear_logistic.py](test_linear_logistic.py). Run it on three real datasets:

```bash
uv run python tracks/04-ml-and-deep-learning/lessons/02-linear-and-logistic-regression/linear_logistic.py
```

```
diabetes (regression):  error 57.1, predicting the mean gives 70.5
tumours (2 classes):    accuracy 96.5%
digits (10 classes):    accuracy 97.8%
```

The three training loops are nearly identical. Logistic regression:

```python
for _ in range(steps):
    p = sigmoid(x @ self.w + self.b)
    error = p - y                                   # prediction minus target
    self.w -= learning_rate * (x.T @ error / len(y) + l2 * self.w)
    self.b -= learning_rate * error.mean()
```

Softmax regression, the same thing with a matrix:

```python
for _ in range(steps):
    p = softmax(x @ self.w + self.b)
    error = (p - one_hot) / len(y)
    self.w -= learning_rate * x.T @ error
    self.b -= learning_rate * error.sum(axis=0)
```

Compare those lines with the output layer of lesson 3.4's network: `dz2 = p − one_hot`, `dW2 = hᵀ @ dz2`. They are the same computation, with the raw input `x` in place of the hidden activations `h`.

The tests check the claims above: the exact solution matches scikit-learn's to floating-point precision, gradient descent reaches the same loss, the initial losses are `ln 2` and `ln 10`, and a 64-pixel digit classifier with one weight vector per class reaches over 95% accuracy.

That last result deserves a moment. A purely linear model, with no hidden layer, classifies handwritten digits at 97.8%. Always find out how far the simple model gets before building a complicated one.

## In production

- `sklearn.linear_model` has `LinearRegression`, `Ridge`, `Lasso` and `LogisticRegression`, with better optimizers than plain gradient descent.
- **Logistic regression on embeddings** is one of the most useful patterns in applied AI. Embed your texts with a pretrained model (lesson 7.4), then train a logistic regression on the vectors. It gives a fast, cheap, strong classifier from a few hundred labelled examples, with no fine-tuning and no LLM call at prediction time.
- In PyTorch, `nn.Linear` is `x W + b`, and `nn.CrossEntropyLoss` combines softmax and cross-entropy, taking logits directly.
- Linear models are **interpretable**: with standardized features, the weights rank the features' influence. That matters in regulated settings.
- Check **calibration** if you act on the probabilities themselves. Logistic regression is usually well calibrated; many neural networks are not.

## Pitfalls

- **Not standardizing.** Slow or diverging gradient descent, and weights that cannot be compared.
- **Reading weights as importance without standardizing.**
- **Treating 0.5 as the only threshold.**
- **Expecting a linear model to fit a non-linear relationship.** Add features such as polynomial terms, or use a different model.
- **`log(0)`** when a predicted probability reaches exactly 0 or 1. Clamp, or compute from logits.
- **Correlated features.** Weights become unstable and hard to interpret; regularization helps.
- **Skipping the baseline model** and going straight to a neural network.

## Exercises

See [exercises.md](exercises.md). Solutions: [linear_logistic_solutions.py](linear_logistic_solutions.py).

## Quiz

1. What loss does linear regression minimize, and logistic regression?
2. What does the sigmoid do, and what is a logit?
3. What should the first loss value be for a 10-class softmax model with zero weights?
4. What is the gradient of the loss at the logits, for both logistic and softmax regression?
5. What shape of decision boundary can logistic regression learn?
6. How is a language model's output layer related to this lesson?

<details>
<summary>Answers</summary>

1. Mean squared error; cross-entropy (log loss).
2. Maps any real number to a value between 0 and 1. The logit is the linear score before the sigmoid.
3. `ln 10 ≈ 2.303`.
4. The predicted probabilities minus the target.
5. A straight line, or a flat hyperplane in higher dimensions.
6. It is softmax regression over the vocabulary, applied to the vector the rest of the network computes.

</details>

## Interview questions

1. **Explain logistic regression.** A linear score through a sigmoid to give a probability; trained by minimizing cross-entropy with gradient descent; linear decision boundary; the threshold is separate.
2. **Why cross-entropy and not squared error for classification?** It is the negative log-likelihood, penalizes confident errors heavily, and gives a clean gradient with sigmoid or softmax, whereas squared error through a sigmoid has vanishing gradients when the prediction is confidently wrong.
3. **Linear regression: closed form or gradient descent?** The closed form is exact but costs roughly the cube of the number of features and needs everything in memory; gradient descent scales to large data and extends to other models.
4. **What does regularization do in a linear model?** Penalizes large weights to reduce overfitting; L2 shrinks all weights, L1 drives some to exactly zero.
5. **You have 500 labelled support tickets and need a classifier. What do you try first?** Embeddings plus logistic regression, with cross-validation and a baseline, before any fine-tuning; compare against an LLM with a few examples in the prompt on cost and accuracy.
6. **How do you interpret the weights of a logistic regression?** With standardized features, sign gives direction and magnitude gives strength; each unit increase multiplies the odds by `e` to the weight; correlated features complicate it.
