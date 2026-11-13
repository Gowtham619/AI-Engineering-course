# Exercises: 4.6 Neural networks in PyTorch

Solutions are in [pytorch_basics_solutions.py](pytorch_basics_solutions.py). Run tests with `uv run --group dl pytest`.

## 0. Tensor warm-up

Predict each result, then check in a Python session.

```python
a = torch.arange(6).reshape(2, 3)        # shape and dtype?
a.float().mean(dim=1)                    # values?
a.T @ a                                  # shape? does it run?
torch.ones(3) + torch.ones(3, 1)         # shape?
torch.tensor([1.0, 2.0]) + torch.from_numpy(np.array([1.0, 2.0]))   # dtype of the result?
x = torch.ones(2, requires_grad=True); (x * 3).sum().backward(); x.grad   # values?
```

<details>
<summary>Answers</summary>

Shape `(2, 3)`, dtype `int64`. `[1., 4.]`. Shape `(3, 3)`, and it runs because both are integers. `(3, 3)`, by broadcasting. `float64`: the NumPy array is 64-bit and the result is promoted. `[3., 3.]`.

</details>

## 1. Write nn.Linear yourself

Write `ManualLinear(n_in, n_out)` as an `nn.Module` using `nn.Parameter` for the weight and bias, with the weight stored as `(n_out, n_in)` like PyTorch's. Copy its parameters into an `nn.Linear` and confirm the outputs match. What does wrapping a tensor in `nn.Parameter` do that a plain tensor attribute does not?

<details>
<summary>Answer</summary>

It registers the tensor with the module, so it appears in `model.parameters()` and `state_dict()`, is moved by `.to(device)`, and has `requires_grad=True`. A plain tensor attribute is invisible to all of those: the optimizer would never update it, and it would not be saved.

</details>

## 2. Write optimizer.step() yourself

Write `manual_sgd_step(parameters, learning_rate)` that performs plain SGD's update, and confirm it matches `torch.optim.SGD`. Two details: the update must happen inside `torch.no_grad()`, and it must be in place. Why each?

<details>
<summary>Answer</summary>

Without `no_grad()`, the update would itself be recorded as part of a graph (and PyTorch forbids in-place changes to a tensor that requires gradients outside it). It must be in place because the model holds a reference to that exact tensor object; `p = p - lr * p.grad` creates a new tensor and leaves the model's parameter unchanged, the bug from lesson 4.5.

</details>

## 3. Inference

Write `predict_proba(model, x)` returning class probabilities: eval mode, no gradients, softmax over the logits. Then write a `predict` that returns the class and the probability the model gave it. Why apply softmax here but not before the loss?

## 4. Early stopping

Write `fit_with_early_stopping(model, train_loader, val_loader, max_epochs, patience, learning_rate)`. Stop when validation loss has not improved for `patience` epochs, restore the best weights, and return the number of epochs run. Train on only 300 digits so overfitting arrives quickly, and plot both loss curves.

## 5. Inspect the gradients

Write `gradient_norms(model)` returning each parameter's gradient norm after a backward pass. Print them for a 6-layer MLP with `tanh` activations and again with ReLU, on one batch. Which layers have the smallest gradients? Lesson 4.7 explains what you see.

## 6. Find the bugs

Each snippet has one bug. Name it.

```python
# A
for x, y in loader:
    loss = loss_fn(torch.softmax(model(x), dim=1), y)
    optimizer.zero_grad(); loss.backward(); optimizer.step()

# B
model.eval()
for x, y in val_loader:
    correct += (model(x).argmax(dim=1) == y).sum()
model_accuracy = correct / len(val_loader.dataset)
for x, y in train_loader:           # next epoch
    ...

# C
total_loss = 0
for x, y in loader:
    loss = loss_fn(model(x), y)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    total_loss += loss

# D
best_state = model.state_dict()
for epoch in range(50):
    train_one_epoch(...)
    if val_loss < best:
        best, best_state = val_loss, model.state_dict()
model.load_state_dict(best_state)

# E
model = MLP().to("cuda")
for x, y in loader:
    loss = loss_fn(model(x), y)
```

<details>
<summary>Answers</summary>

A: softmax is applied before `CrossEntropyLoss`, which applies it again. B: no `torch.no_grad()`, wasting memory, and more seriously no `model.train()` before the next training epoch, so dropout stays off. C: accumulating the loss tensor keeps every step's graph alive; use `loss.item()`. D: `state_dict()` returns references to the live tensors, so `best_state` always holds the latest weights; `copy.deepcopy` it. E: the batches are still on the CPU; move `x` and `y` to the model's device.

</details>

## 7. Stretch: overfit one batch

A standard debugging step: take a single batch of 16 examples and train on it alone for 200 steps. A correct model and loop should drive the loss to nearly zero and reach 100% accuracy on that batch. Do it. Then break something on purpose, such as passing only some parameters to the optimizer, and watch the check fail.
