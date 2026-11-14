# P06 PyTorch image classifier

**Track:** 4. **Time:** 12-15 hours. **Prerequisites:** lessons 4.1, 4.6, 4.7, 4.8. **Needs:** `uv sync --group dl`.

## What you build

An image classifier with everything around the model that a real training run needs: a baseline to beat, augmentation, a learning-rate schedule, checkpoints you can resume from, and an error analysis that says what the model gets wrong and how confidently.

```
$ uv run --group dl python p06_classifier.py
digits: 1,257 train / 270 val / 270 test, images (1, 8, 8), device cpu
parameters: 112,106
linear baseline test accuracy: 97.0%
model test accuracy:           98.5% (best validation epoch: 10 of 15)
weakest class: 8 at 94.4%
most confused (true -> predicted, count): [('9', '1', 1), ('8', '6', 1), ('3', '9', 1)]
  test image 108: true 3, predicted 9 with 55% confidence
```

P05 was about what a framework does. This project is about what an engineer does with one. The model is the smallest part of the code. Most of it is the pipeline, and the pipeline is what transfers: fine-tuning a language model in Track 5 uses this same loop, schedule, checkpointing and evaluation, with a different model in the middle.

## The data

Two datasets, behind the same interface, both provided by the starter.

| | Digits | CIFAR-10 |
|---|---|---|
| Images | 1,797, greyscale, 8 × 8 | 60,000, colour, 32 × 32 |
| Classes | Digits 0-9 | Aeroplane, car, bird, cat, deer, dog, frog, horse, ship, lorry |
| Source | Bundled with scikit-learn | Downloaded by torchvision, about 170 MB |
| Training time | Seconds on a CPU | Minutes on a GPU, much longer on a CPU |

**Develop on digits.** Everything, including your tests, should run offline in seconds. Then run the same code on CIFAR-10 for the result you report. Your model must therefore work for both image sizes and channel counts without changes.

## Requirements

### Data

1. Standardize images per channel using the **training set's** statistics only.
2. **Augment** training batches with random small shifts, and with left-right flips where that preserves the label. It does for a photo of a ship. It does not for a digit.

### Models

3. A **baseline**: softmax regression on raw pixels, trained properly, with its own learning rate.
4. A **CNN** with residual blocks and normalization, ending in global average pooling so that it accepts any image size.

### Training

5. AdamW with weight decay, **warm-up and cosine decay** of the learning rate, and gradient clipping.
6. Evaluate on the validation set after every epoch. Finish holding the weights from the **best validation epoch**.
7. **Checkpoint** every epoch with everything needed to resume: model, optimizer, scheduler, history, and random-number state.
8. **Resuming must be exact**: a run interrupted and resumed gives the same history as one that ran straight through.

### Evaluation

9. Report test accuracy for the baseline and the model, once, at the end.
10. A **confusion matrix**, per-class accuracy, and the most confused pairs of classes.
11. The **most confidently wrong** test predictions: which image, true class, predicted class and confidence.

### Tests

12. Offline, on digits, in well under a minute: shapes for both image sizes, augmentation, the schedule, that the model beats the baseline, exact resume, and the analysis functions on hand-made inputs.

## Getting started

Copy [starter/p06_classifier_starter.py](starter/p06_classifier_starter.py) into your repository as `p06_classifier.py`.

Suggested order, each step verified before the next:

1. `normalize`, and the baseline with a plain training loop. Record its test accuracy. This is your number to beat, so train it properly: sweep its learning rate.
2. A small CNN. **Overfit one batch first** (lesson 4.7). If it cannot reach nearly zero loss on 32 images, stop and debug.
3. Train on the full digits set. Compare with the baseline.
4. Add the learning-rate schedule and log the learning rate per epoch so you can see its shape.
5. Add augmentation. Check a few augmented images by eye.
6. Add checkpointing, then the resume test. This is the fiddliest part; expect to discover state you forgot to save.
7. Error analysis functions, tested on tiny hand-made tensors where you know the answer.
8. Only now, CIFAR-10.

Questions to answer in your README:

- By how much does your model beat the baseline on each dataset? Is the difference on digits larger than its confidence interval (lesson 3.9)?
- Which two classes does the model confuse most on CIFAR-10, and why might that be?
- Look at your five most confidently wrong predictions. Are any of them arguably mislabelled, or genuinely ambiguous?
- What did augmentation change? Compare runs with and without it.
- What was missing from your first checkpoint that made resuming inexact?

## Done when

- The model beats a properly trained baseline on both datasets, and you state both numbers.
- An interrupted run resumes to an identical result.
- Tests pass offline on digits.
- Your README includes the confusion analysis and a discussion of the worst mistakes, with images.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Baseline | A linear model, trained with a tuned learning rate | Reported with a confidence interval |
| Model | Beats the baseline on both datasets | Each design choice justified by an ablation |
| Training | Schedule, augmentation, clipping, best-epoch weights | Learning rate, loss and accuracy curves plotted |
| Checkpointing | Run can be resumed | Resume is exact, proven by a test |
| Error analysis | Confusion matrix and worst mistakes | Mistakes inspected and categorized: ambiguous, mislabelled, real failures |
| Tests | Offline and fast | Analysis functions tested on hand-made cases |

## Stretch goals

- **Transfer learning.** Replace your CNN with a pretrained model from `torchvision.models`, swap its final layer, and fine-tune on CIFAR-10. Compare accuracy and training time with your model trained from scratch. This is how image models are built in practice.
- **Ablations.** Remove one ingredient at a time, residual connections, normalization, augmentation, the schedule, and tabulate what each is worth.
- **Mixed precision** with `torch.autocast` on a GPU. Measure the speed-up.
- **Calibration.** Bin predictions by confidence and plot accuracy within each bin. Is the model's 90% really 90%?
- **Test-time robustness.** Evaluate on shifted, blurred or noisy test images, as lesson 4.8 did.

## Reference solution

[solution/p06_classifier.py](solution/p06_classifier.py), tested by [solution/test_p06_classifier.py](solution/test_p06_classifier.py). Open it after yours meets the bar.

**On digits**, 15 epochs on a laptop CPU in about 20 seconds:

| Model | Test accuracy |
|---|---|
| Linear baseline, learning rate 0.02 | 97.0% |
| Residual CNN, 112,106 parameters | 98.5% |

Two notes on those numbers. The baseline first scored 91.9%, because it had been given the CNN's learning rate. Tuned, it reached 97.0%. An undertrained baseline makes any model look good, and is one of the most common ways results are overstated. And the test set has 270 images, so the 1.5-point gap is four images: suggestive, not conclusive.

**On CIFAR-10**, 20 epochs at batch size 128 on an Apple Silicon GPU, in roughly half an hour:

```bash
uv run --group dl python projects/P06-pytorch-image-classifier/solution/p06_classifier.py --dataset cifar10 --epochs 20 --batch-size 128
```

| Model | Test accuracy |
|---|---|
| Linear baseline | 36.2% |
| Residual CNN, 1,923,914 parameters | 90.7% |

| Epoch | Training loss | Validation accuracy |
|---|---|---|
| 1 | 1.386 | 45.2% |
| 6 | 0.422 | 84.3% |
| 11 | 0.207 | 89.2% |
| 16 | 0.075 | 91.1% |
| 20 | 0.046 | 91.1% |

What the error analysis found:

- **Weakest class:** cat, at 79.1%.
- **Most confused pairs:** cat predicted as dog 89 times, dog as cat 68 times, cat as deer 34 times. Four-legged animals in similar poses are the hard cases, as you would expect.
- **Most confident mistakes:** a cat called a frog and a dog called a deer, each with a reported confidence of 100%. Look at such images in your own run: some are odd crops or ambiguous, and they also show that a softmax confidence of 100% is not a guarantee (lesson 4.8, exercise 6).

Three things to read from the curve. Validation accuracy stopped improving around epoch 16 while training loss kept falling, from 0.075 to 0.046: the start of overfitting (lesson 4.4). The contrast with digits is the lesson of 4.8 made concrete: on small centred digits a linear model reaches 97%, and on real photographs it reaches 36%, because here the features have to be learned. And the baseline used the learning rate tuned on digits; a sweep would likely raise it a few points, which would not change the conclusion. The test set has 10,000 images, so the model's accuracy is known to within about ±0.6 points.

Results will differ slightly between machines and GPU types.
