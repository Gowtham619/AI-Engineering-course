# Exercises: 4.7 Training deep networks

Solutions are in [training_deep_solutions.py](training_deep_solutions.py).

## 0. By hand

1. A signal is multiplied by 0.8 at each of 50 layers. What is left? What if the factor is 1.2? (`ln 0.8 ≈ −0.223`, `ln 1.2 ≈ 0.182`.)
2. A layer has 512 inputs. What standard deviation should its weights have under He initialization? Under Xavier?
3. A language model has a vocabulary of 32,000 tokens. Its first reported training loss is 10.4. Is that healthy? What if it were 0.5, or 60?

<details>
<summary>Answers</summary>

1. `0.8⁵⁰ = e^(−11.2) ≈ 0.000014`. `1.2⁵⁰ = e^(9.1) ≈ 9,100`. A 20% deviation per layer becomes five orders of magnitude over 50 layers.
2. He: `√(2 / 512) = 0.0625`. Xavier: `√(1 / 512) ≈ 0.044`.
3. `ln 32,000 ≈ 10.37`, so 10.4 is exactly what an untrained model should report. A first loss of 0.5 means the model already "knows" the answers, which points to leakage of labels into inputs. A loss of 60 means badly scaled initial logits or a loss summed instead of averaged.

</details>

## 1. RMSNorm

Most current language models replace layer normalization with **RMSNorm**: divide each example by the root-mean-square of its features and multiply by a learned scale. No mean subtraction, no bias. Write `rms_norm(x, weight, eps)` and check it against `nn.RMSNorm`. Show that multiplying the input by 10 does not change the output.

## 2. Apply an initialization

Write `apply_init(model, scheme)` that re-initializes every `nn.Linear` in a model with normally distributed weights of the right standard deviation for `"he"`, `"xavier"`, `"small"` or `"large"`, and zero biases. Build a 20-layer ReLU network, apply each scheme, and record whether it passes the one-batch check.

## 3. Dead ReLUs

A ReLU unit is **dead** if it outputs zero for every input: it then gets zero gradient and can never recover. Write `dead_relu_fraction(activations)` for a `(batch, units)` tensor of post-ReLU activations. Train a small ReLU network with a learning rate that is far too high for a few steps and measure the fraction of dead units before and after.

## 4. Learning-rate range test

Write `lr_range_test(model, x, y, learning_rates, steps)`: for each learning rate, start from the same initial weights, train for a few steps, and record the loss. Restore the model afterwards. Run it for rates from 10⁻⁵ to 10⁴ in powers of ten and plot loss against learning rate on a log axis. Describe the three regions of the curve and where you would set the learning rate.

<details>
<summary>Answer</summary>

Too small: the loss hardly moves. A middle band: the loss drops fastest. Too large: the loss rises or becomes infinite. Choose a rate somewhat below the point where the loss starts to rise, roughly a tenth of it, not the single best value, since the best value in a short test is close to the edge of instability.

</details>

## 5. Read the curves

Write `diagnose_curve(train_losses, val_losses, n_classes)` returning `"not learning"`, `"diverged"`, `"overfitting"` or `"healthy"`. Then, for each description, say what you would check or change first:

1. Loss is 2.30 for every one of 500 steps, on a 10-class problem.
2. Loss falls to 0.4 by step 200, then becomes `NaN` at step 215.
3. Training loss 0.02, validation loss 1.9.
4. Training loss 0.9, validation loss 0.6.

<details>
<summary>Answers</summary>

1. The model is at chance and not moving: check that the optimizer was given the parameters, that gradients are non-zero, and the learning rate. Run the one-batch check.
2. Divergence after a period of learning: a gradient spike. Add gradient clipping, lower the learning rate, and check for a bad batch or a `log(0)`.
3. Overfitting: more data, regularization, early stopping.
4. Often normal: dropout is active in training and off in validation, and training loss is averaged over an epoch during which the model was still improving. Check for leakage only if the gap is large.

</details>

## 6. Depth experiment

Using `DeepMLP`, run the one-batch check at depths 2, 5, 10, 20 and 40, for four variants: plain, residual only, norm only, and both. Make a table of final losses. At what depth does the plain network stop learning? Which single addition helps more?

## 7. Stretch: batch norm's batch-size problem

Train a small classifier with `nn.BatchNorm1d` on the digits using batch sizes 2, 8 and 64, and again with `nn.LayerNorm`. Compare validation accuracy. Explain what happens to batch statistics computed from two examples.
