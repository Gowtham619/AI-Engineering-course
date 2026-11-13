# P05 Autograd engine and MLP

**Track:** 4. **Time:** 12-15 hours. **Prerequisites:** lessons 3.4, 3.8, 4.5.

## What you build

A small deep learning framework: a reverse-mode autograd engine that works on NumPy arrays, the layers and optimizers to go with it, and a multilayer perceptron trained with it to classify handwritten digits.

```
$ uv run python p05_autograd.py
1437 training digits, 360 test digits, 6,570 parameters
before training: test accuracy 9.2%
loss per epoch: 1.289 -> 0.0050
after training:  train accuracy 100.0%, test accuracy 98.6%
```

Lesson 4.5's engine tracked one number per object, which is clear and far too slow for real data. This project makes the step every framework makes: from scalars to **tensors**. One operation now handles a whole array, so a layer is one matrix multiplication. The design is the same; what is new is getting gradients right when shapes broadcast.

When you finish, you will have written, at small scale, everything `torch.Tensor`, `nn.Linear`, `nn.CrossEntropyLoss` and `torch.optim.Adam` do. That is the best possible preparation for lesson 4.6, and "implement backpropagation" stops being a frightening interview question.

## The data

`sklearn.datasets.load_digits()`: 1,797 images of handwritten digits, 8 × 8 pixels, bundled with scikit-learn, so nothing is downloaded. The starter provides `load_digits_split`, which scales pixels to 0-1 and holds out 20% for testing.

## Requirements

### The engine

1. A `Tensor` class wrapping a NumPy array, with `data`, `grad` and a record of how it was computed.
2. **Operations with correct gradients**: addition, multiplication, negation, subtraction, division, power, matrix multiplication, `relu`, `tanh`, `exp`, `log`, `sum`, `mean` and `reshape`.
3. **Broadcasting**: `(5, 3) + (3,)`, `(5, 3) * (5, 1)` and array-with-scalar must all produce correct gradients. A value that was broadcast was used several times, and its gradient is the sum over those uses.
4. `backward()` on a scalar tensor fills in `grad` for everything it depends on, visiting nodes in reverse topological order. It must work on deep graphs.
5. A fused, numerically stable `cross_entropy(logits, targets)`. It must not overflow on logits of 1,000.

### The network

6. `Linear` and `MLP` with ReLU activations and a sensible weight initialization.
7. At least one optimizer with `zero_grad()` and `step()`: SGD with momentum, Adam, or both.
8. A mini-batch training loop with shuffling.

### Verification

9. **Every operation is checked against numerical gradients**, including the broadcasting cases.
10. The full network's gradients **match PyTorch's**. Skip this test when PyTorch is not installed (`pytest.importorskip("torch")`).
11. The MLP reaches **at least 95% test accuracy** on the digits.

Use only NumPy for the engine. PyTorch may appear in tests only.

## Getting started

Copy [starter/p05_autograd_starter.py](starter/p05_autograd_starter.py) into your repository as `p05_autograd.py`.

Suggested order:

1. **Write the gradient checker first.** A function that takes an expression and some input arrays, runs your `backward()`, and compares every gradient with central differences. You will run it after every operation you add. Without it you are guessing.
2. `unbroadcast`, on paper before in code. Then `__add__` (provided) passes its checks.
3. `backward()`, tested on `(a + a).sum()`.
4. Element-wise operations one at a time, each checked. Then `sum` and `mean` with an axis, which are the fiddliest.
5. `__matmul__`. Use lesson 3.4's shape reasoning.
6. `cross_entropy`, checked numerically and for stability.
7. `Linear`, `MLP`, an optimizer, the training loop.
8. Train. If accuracy is stuck near 10%, the engine's gradients are fine and the problem is initialization or the learning rate; if the loss is `nan`, it is the learning rate or the cross-entropy.

Questions to answer in your README:

- Why must `(5, 3) + (3,)` sum the gradient over the first axis for the second operand?
- Why fuse softmax and cross-entropy into one operation instead of composing `exp`, `sum` and `log`?
- What does your weight initialization do, and what happens with weights drawn from a standard normal instead?
- Where does the memory go during a training step?

## Done when

- All operations pass numerical gradient checks, broadcasting included.
- Network gradients match PyTorch's to high precision.
- The MLP reaches at least 95% test accuracy, and training takes seconds, not minutes.
- Your README answers the questions above.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Correctness | All listed operations with correct gradients | Gradients match PyTorch to 10 decimal places |
| Broadcasting | The three required cases work | A general `unbroadcast` tested on higher-rank shapes |
| Stability | Cross-entropy survives large logits | Explains the log-sum-exp trick in the README |
| Tests | A numerical check per operation | One reusable checker; edge cases such as a tensor used twice and non-scalar `backward()` |
| Training | At least 95% test accuracy | Compares optimizers and initializations with numbers |
| Design | Operations are small and uniform | A new operation can be added in under ten lines |

## Stretch goals

- **MNIST.** Download the real 28 × 28 dataset and reach 97% with the same code. Only the input size changes.
- **More layers**: dropout (lesson 4.4), and a normalization layer once you have done lesson 4.7.
- **Convolution.** Add a `conv2d` operation with its backward pass, after lesson 4.8.
- **Weight decay** in the optimizer, decoupled as in AdamW.
- **Draw the graph** of a small computation with Graphviz, as text or as an image.
- **Profile it.** Where does the time go for one training step? Compare with the same network in PyTorch.

## Reference solution

[solution/p05_autograd.py](solution/p05_autograd.py), tested by [solution/test_p05_autograd.py](solution/test_p05_autograd.py). Open it after yours meets the bar.

Its results on the digits, with a 64-64-32-10 network of 6,570 parameters trained for 20 epochs:

| Model and optimizer | Test accuracy |
|---|---|
| Untrained | 9.2% |
| No hidden layer, Adam | 96.7% |
| MLP, SGD with momentum 0.9 | 98.3% |
| MLP, Adam | 98.6% (98.6% to 98.9% across three seeds) |

Training takes about three seconds on a laptop CPU. Note the second row: a linear model already reaches 96.7%, so the hidden layers buy about two points. On a 360-image test set, one image is 0.28 points, so differences between the last two rows are within noise (lesson 3.9).
