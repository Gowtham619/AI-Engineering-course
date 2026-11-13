# 4.8 Convolutional networks

**Time:** about 4 hours. **Prerequisites:** 4.6, 4.7. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Compute a convolution by hand and predict a layer's output shape
- Explain weight sharing, and why a convolution has so few parameters
- Distinguish translation equivariance from translation invariance
- Build and train a small CNN, and make it robust with data augmentation

## Why it matters

Convolutional networks made computer vision work, and they introduce an idea that runs through all of deep learning: **build what you know about the data into the architecture**. An image has local structure, and an object is the same object wherever it appears. A network designed around those two facts needs far fewer parameters and far less data than one that must discover them.

You will meet convolutions again in audio models, in the image encoders of multimodal LLMs, and as the patch-embedding step of vision transformers. And the question this lesson raises, what an architecture gives you for free versus what it must learn from data, is the right question to ask about any model, transformers included.

## Concept

### The problem with fully connected layers on images

A 224 × 224 colour image has 150,528 numbers. A fully connected layer from that to just 16 units has 2.4 million weights, and it treats every pixel position as unrelated to every other. It would have to learn "a vertical edge" separately at every location in the image.

### Convolution

A convolution uses a small grid of weights, a **filter** or **kernel**, typically 3 × 3. Slide it across the image. At each position, multiply the filter by the patch of image underneath it, element by element, and add up the results. That sum is one number of the output.

Worked example: a 3 × 3 image and a 2 × 2 filter.

```
image           filter
1 2 3           1  0
4 5 6           0 -1
7 8 9
```

Top-left position: the patch is `[[1, 2], [4, 5]]`, and `1·1 + 2·0 + 4·0 + 5·(−1) = −4`. Slide one step right: the patch is `[[2, 3], [5, 6]]`, giving `2 − 6 = −4`. The full output is 2 × 2, all −4, because this filter computes "top-left minus bottom-right" and that difference is the same everywhere in this image.

Each output number is a dot product between the filter and a patch: a measure of how much that patch looks like the filter (lesson 3.1). **A filter is a pattern detector**, and its output, a **feature map**, records where in the image the pattern occurs.

A filter that detects vertical edges:

```
-1 0 1
-1 0 1
-1 0 1
```

On an image that is dark on the left and bright on the right, one row of the output is `[0, 3, 3, 0]`: zero where the image is uniform, strongly positive at the boundary.

In a CNN the filter values are not designed by hand. They are **learned** by gradient descent, like any other weights.

### Two ideas that make it efficient

**Local connectivity.** Each output depends on a small patch, not the whole image.

**Weight sharing.** The *same* filter is applied at every position. A 3 × 3 filter on a 3-channel image has 27 weights plus a bias, whether the image is 8 × 8 or 4,000 × 4,000.

Together: a layer of 16 such filters has `16 × 27 + 16 = 448` parameters. The fully connected alternative for a 224 × 224 image has over 5,000 times as many.

### The vocabulary

| Term | Meaning |
|---|---|
| **Channels** | The depth of an image or feature map. A colour image has 3; a layer with 16 filters outputs 16 |
| **Kernel size** | The filter's height and width, usually 3 |
| **Stride** | How far the filter moves each step. Stride 2 halves the output size |
| **Padding** | Zeros added around the border so the filter can sit over edge pixels. Padding 1 with a 3 × 3 kernel keeps the size unchanged |

A filter spans **all input channels** at once: with 16 input channels, a "3 × 3" filter really has `16 × 3 × 3` weights. A layer's weight tensor has shape `(output channels, input channels, kernel height, kernel width)`.

**Output size**, the formula to memorize:

```
output = (input + 2 × padding − kernel) / stride + 1        (rounded down)
```

| Input | Kernel | Stride | Padding | Output |
|---|---|---|---|---|
| 8 | 3 | 1 | 1 | 8 |
| 32 | 5 | 1 | 0 | 28 |
| 224 | 7 | 2 | 3 | 112 |
| 28 | 2 | 2 | 0 | 14 |

### Pooling

**Max pooling** replaces each small block, usually 2 × 2, with its largest value. It halves the height and width, which cuts computation, and it makes the result slightly tolerant of small shifts: if a feature moves by one pixel within a block, the maximum is unchanged.

### Building up a hierarchy

Stack convolution layers and each one detects patterns in the previous layer's feature maps. Early layers find edges and colour blobs. The next find corners and textures. Deeper ones respond to parts of objects.

The **receptive field** of a unit is the region of the original image that can affect it. One 3 × 3 layer sees 3 × 3 pixels. Two stacked see 5 × 5, three see 7 × 7, and pooling makes it grow faster. Depth is how a network built from tiny filters comes to see whole objects.

The standard shape of a CNN: as layers go deeper, spatial size shrinks and the number of channels grows. Then a final step turns the feature maps into class scores.

### Equivariance and invariance

These two words are often confused, and the difference has practical consequences.

**Translation equivariance**: shift the input, and the output shifts by the same amount. Convolution has this property exactly. A cat detector that fires at the left of a feature map will fire at the right if the cat moves right.

**Translation invariance**: shift the input, and the output *does not change*. A classifier should have this: a shifted cat is still a cat. Convolution alone does **not** provide it. It comes from what follows the convolutions, and from the training data.

An experiment makes this concrete. Train on 8 × 8 handwritten digits, then test on the same test images moved one pixel to the right:

| Model | Parameters | Test accuracy | Shifted one pixel |
|---|---|---|---|
| MLP | 9,610 | 99.2% | 51.9% |
| CNN | 9,930 | 99.2% | 64.4% |
| CNN, global average pooling | 5,130 | 94.4% | 90.8% |
| MLP, trained on shifted copies | 9,610 | 96.4% | 95.0% |
| CNN, trained on shifted copies | 9,930 | 99.4% | 98.6% |

Several things here are worth being honest about:

1. **On small, centred images the CNN only ties the MLP.** Both reach 99.2%. The advantage of convolution grows with image size and variety; it is not automatic.
2. **Neither is shift-invariant out of the box.** A one-pixel shift costs the plain CNN 35 points. Its final linear layer reads a flattened 4 × 4 grid and so still depends on *where* each feature is.
3. **Global average pooling** averages each feature map over the whole image, discarding position. That gives much better tolerance to shifts, at a cost in accuracy here, because for digits position carries real information.
4. **Data augmentation is what fixes it.** Training on copies shifted left and right brings the CNN to 98.6% on shifted images.
5. **The CNN gets more from the same augmentation.** With identical augmented data it scores 99.4% and 98.6% against the MLP's 96.4% and 95.0%. Weight sharing lets it apply what it learned from a shifted copy everywhere; the MLP must relearn each pattern at each position.

That last point is the real meaning of **inductive bias**: an architecture's built-in assumptions do not replace data, they make data go further.

## Build it from scratch

[conv_nets.py](conv_nets.py), tested in [test_conv_nets.py](test_conv_nets.py). Run it for the table above:

```bash
uv run --group dl python tracks/04-ml-and-deep-learning/lessons/08-convolutional-networks/conv_nets.py
```

Convolution as loops over output positions:

```python
for i in range(out_h):
    for j in range(out_w):
        patch = x[:, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
        out[:, :, i, j] = torch.einsum("bchw,ochw->bo", patch, weight)
```

The `einsum` line reads: for each example `b` and each filter `o`, multiply patch and filter and sum over channels `c` and both kernel axes `h`, `w`. It is the dot product described above, for a whole batch and all filters at once. The function is tested against `torch.nn.functional.conv2d` for four combinations of stride and padding.

The network, with shapes in the comments:

```python
self.features = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),      # (1, 8, 8)  -> (16, 8, 8)
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),     # (16, 8, 8) -> (32, 8, 8)
)
self.pool = nn.MaxPool2d(2)                                     # (32, 8, 8) -> (32, 4, 4)
self.classifier = nn.Linear(32 * 4 * 4, n_classes)
```

Writing the shape after every layer, as a comment, is a habit worth keeping. The most common CNN bug is a wrong number in that final `Linear`.

`test_convolution_is_translation_equivariant` checks the exact property: shifting then convolving equals convolving then shifting, away from the borders. `test_cnn_learns_digits_but_is_not_shift_invariant_by_itself` and the test after it pin down the experiment's two main findings.

## In production

- **ResNet** is the classic architecture: convolution blocks with batch normalization and residual connections (lesson 4.7). Exercise 5 builds its block. **EfficientNet** and **ConvNeXt** are later refinements.
- **Use a pretrained model.** Almost nobody trains an image model from scratch. Take one trained on a large dataset, replace the final layer, and fine-tune. `torchvision.models` and the `timm` library provide hundreds. This is transfer learning, and project P06 uses it as a stretch goal.
- **Vision transformers** now match or beat CNNs given enough data. Their first step cuts the image into patches and applies what is, mathematically, a convolution with stride equal to the kernel size.
- **Multimodal LLMs** use an image encoder to turn a picture into a sequence of vectors that the language model reads like tokens (lesson 5.11).
- **Augmentation** is standard: random crops, flips, colour changes. `torchvision.transforms` provides them. Choose transformations that preserve the label: flipping a photo of a dog is fine; flipping a digit 6 is not.
- **1D convolutions** process audio and other sequences; exercise 4 builds one.
- PyTorch images are `(batch, channels, height, width)`. Many other libraries put channels last.

## Pitfalls

- **Wrong flattened size** going into the first linear layer. Compute shapes layer by layer.
- **Forgetting the channel dimension.** A greyscale batch must be `(n, 1, h, w)`, not `(n, h, w)`.
- **Expecting invariance from the architecture alone.** Test on shifted, rotated or rescaled inputs before believing it.
- **Augmentations that change the label.**
- **Normalizing test images differently from training images.**
- **Batch norm with a tiny batch**, or left in training mode at inference.
- **Training from scratch on little data** when a pretrained model exists.
- **Evaluating only on clean, centred test images** that look like the training set. Real inputs are cropped, shifted and badly lit.

## Exercises

See [exercises.md](exercises.md). Solutions: [conv_nets_solutions.py](conv_nets_solutions.py).

## Quiz

1. A 3 × 3 convolution with 64 filters is applied to a 32-channel input. How many parameters?
2. What is the output size for a 28 × 28 input, kernel 5, stride 1, no padding?
3. What is weight sharing?
4. Convolution is translation-equivariant. What does that mean, and what does it not mean?
5. What does max pooling do?
6. In the experiment, what fixed the sensitivity to shifts?

<details>
<summary>Answers</summary>

1. `64 × 32 × 3 × 3 + 64 = 18,496`.
2. `(28 − 5) / 1 + 1 = 24`.
3. The same filter weights are used at every position of the image.
4. A shifted input produces a correspondingly shifted output. It does not mean the final prediction is unchanged by a shift; that is invariance.
5. Replaces each block with its maximum, shrinking the feature map and adding tolerance to small shifts.
6. Training on shifted copies of the images: data augmentation.

</details>

## Interview questions

1. **Why are CNNs better suited to images than fully connected networks?** Local connectivity and weight sharing match the structure of images, giving far fewer parameters and better data efficiency; hierarchical features with growing receptive fields.
2. **Compute the output shape and parameter count of a convolution layer.** The size formula; `out × in × k × k + out`.
3. **Equivariance versus invariance.** Convolution is equivariant to translation; invariance comes from pooling, global pooling and augmentation; neither holds for rotation or scale without more work.
4. **What is a receptive field and how does it grow?** The input region affecting a unit; grows with each layer's kernel and multiplies with stride.
5. **How would you build an image classifier with 2,000 labelled images?** Fine-tune a pretrained model with augmentation, a held-out validation set and early stopping; do not train from scratch.
6. **CNN or vision transformer?** CNNs are more data-efficient thanks to stronger built-in assumptions; transformers scale better with very large datasets and pretraining; in practice, choose a pretrained model of either kind.
