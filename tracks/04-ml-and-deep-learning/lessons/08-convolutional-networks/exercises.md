# Exercises: 4.8 Convolutional networks

Solutions are in [conv_nets_solutions.py](conv_nets_solutions.py).

## 0. By hand

1. Convolve this image with this filter (no padding, stride 1):

```
image           filter
0 1 2 3         1 1
4 5 6 7         1 1
8 9 10 11
```

2. Apply 2 × 2 max pooling to `[[1, 3, 2, 0], [5, 4, 1, 1], [0, 0, 7, 2], [1, 2, 3, 8]]`.
3. A 3-channel 64 × 64 image goes through `Conv2d(3, 16, kernel 5, stride 1, padding 2)`, a 2 × 2 max pool, then `Conv2d(16, 32, kernel 3, stride 2, padding 1)`. Give the shape after each step.

<details>
<summary>Answers</summary>

1. The filter sums each 2 × 2 patch: `[[10, 14, 18], [26, 30, 34]]`.
2. `[[5, 2], [2, 8]]`.
3. `(16, 64, 64)`, since `(64 + 4 − 5) + 1 = 64`. Then `(16, 32, 32)`. Then `(32 + 2 − 3) / 2 + 1 = 16` rounded down, so `(32, 16, 16)`.

</details>

## 1. Trace shapes

Write `shape_through(layers, channels, size)` that returns the `(channels, height, width)` after each layer of a network on square images, where each layer is `("conv", out_channels, kernel, stride, padding)` or `("pool", 0, kernel, stride, 0)`. Verify it against real PyTorch layers by pushing a zero tensor through them.

## 2. Count parameters

Write `conv_parameters(in_channels, out_channels, kernel)`. The first layer of ResNet is 64 filters of size 7 × 7 on a 3-channel image. How many parameters? How many would a fully connected layer from a 224 × 224 colour image to 64 units have?

<details>
<summary>Answer</summary>

`64 × 3 × 49 + 64 = 9,472`. The fully connected layer would have `150,528 × 64 + 64 ≈ 9.6 million`, about a thousand times more, and would work only for that exact image size.

</details>

## 3. Receptive field

Write `receptive_field(layers)` for a list of `(kernel, stride)` pairs: the number of input pixels along one axis that can influence one output unit. Each layer adds `(kernel − 1) × (product of earlier strides)`. How many 3 × 3 layers with stride 1 are needed for a unit to see a 21-pixel-wide region? How does one stride-2 layer near the start change that?

<details>
<summary>Answer</summary>

Each stride-1 3 × 3 layer adds 2, so ten layers give `1 + 20 = 21`. After a stride-2 layer, each later layer adds 4 instead of 2, so the field grows twice as fast. This is why real networks downsample early: it is the cheap way to see more of the image.

</details>

## 4. Convolution over a sequence

Write `conv1d(x, weight)` for input `(batch, channels, length)` and weight `(out_channels, channels, kernel)`, and check it against `torch.nn.functional.conv1d`. A 1D convolution with kernel 3 over a sequence of word vectors detects patterns in three consecutive words. What can it not capture that attention (lesson 4.11) can?

<details>
<summary>Answer</summary>

Relationships between words far apart. Its receptive field is fixed and local, so connecting word 1 to word 50 needs many stacked layers. Attention relates any two positions in a single step.

</details>

## 5. A residual block

Write `ResidualConvBlock(channels)`: convolution, batch norm, ReLU, convolution, batch norm, then add the block's input and apply ReLU. The two convolutions must preserve the shape so the addition is valid. Verify that if the second convolution and norm are zeroed out, the block passes its input through (after the ReLU).

## 6. Look at what it learned

Train `SmallCNN` on the digits. Plot the 16 first-layer filters as 3 × 3 images, and the 16 feature maps they produce for one digit. Can you name what any of the filters detect? Then feed the network an image of pure noise and record its prediction and confidence. What does that tell you about the meaning of the softmax output?

<details>
<summary>Answer</summary>

The network usually assigns noise to some digit, often with high confidence. Softmax must distribute probability among the classes it knows; it has no way to say "none of these". Confidence on inputs unlike the training data is not trustworthy, which matters whenever a model meets unexpected input in production.

</details>

## 7. Stretch: rotation

Convolution is equivariant to translation, not rotation. Rotate the test digits by 15, 30 and 90 degrees (`torchvision.transforms.functional.rotate`) and measure accuracy. Then train with random small rotations as augmentation and measure again. For which angles is augmenting with rotation a mistake on this dataset?
