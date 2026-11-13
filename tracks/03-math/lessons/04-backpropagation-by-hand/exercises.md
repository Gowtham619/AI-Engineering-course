# Exercises: 3.4 Backpropagation by hand

Solutions are in [backprop_by_hand_solutions.py](backprop_by_hand_solutions.py). Check every backward pass you write against numerical gradients.

## 1. A graph on paper

For `d = a·b`, `e = d + c`, `L = e²` with `a = 2`, `b = −3`, `c = 10`, compute every forward value and every gradient by hand. Then write `tiny_graph(a, b, c)` returning them all, and check your paper against it.

Now change the graph to `L = (a·b + a)²`, where `a` is used twice. What is `dL/da`?

<details>
<summary>Answer</summary>

With `a = 2`, `b = −3`: `e = −6 + 2 = −4`, `L = 16`, `dL/de = −8`. `a` receives gradient through the product, `−8 · b = 24`, and through the addition, `−8`. A value used in two places collects the sum: `dL/da = 16`.

</details>

## 2. Swap the activation

Rewrite the network with ReLU instead of tanh: `forward_relu` and `backward_relu`. Only one line of the backward pass changes. Which cached value does it need, and why is it different from the tanh case?

<details>
<summary>Answer</summary>

ReLU's derivative is 1 where the *input* `z1` was positive and 0 elsewhere, so `z1` must be cached. Tanh's derivative can be written in terms of its *output*, `1 − h²`, so only `h` is needed.

</details>

## 3. Weight decay

Add an L2 penalty to the loss: `(weight_decay / 2) × Σ W²` over both weight matrices, not the biases. Write `loss_with_l2` and `backward_with_l2`. What does the penalty add to each weight's gradient, and what does that do to the weights during training?

## 4. Derive the shortcut

Derive `∂loss/∂z = p − one_hot(y)` for a single example. Start from `loss = −log p_c` where `c` is the correct class, and use the softmax Jacobian from lesson 3.3's exercise 3. Two cases: the logit of the correct class, and any other logit.

<details>
<summary>Answer</summary>

`∂loss/∂p_c = −1/p_c`. For the correct class, `∂p_c/∂z_c = p_c(1 − p_c)`, so the gradient is `−(1 − p_c) = p_c − 1`. For another class `j`, `∂p_c/∂z_j = −p_c p_j`, so the gradient is `(−1/p_c)(−p_c p_j) = p_j`. Together: `p − one_hot(y)`.

</details>

## 5. Three layers

Extend the network to two hidden layers. Write its forward and backward passes and gradient-check them. Notice that you added one more copy of the same two patterns and nothing else.

## 6. Break it and find it

Introduce each of these bugs into `backward` in turn, run the gradient check, and note which parameters' gradients it flags. Then check whether training on XOR still converges.

1. Remove the division by `n`.
2. Replace `1 - h ** 2` with `1 - h`.
3. Forget to sum `db1` over the batch (use `dz1[0]`).

<details>
<summary>Answer</summary>

All three fail the gradient check. Bug 1 is flagged on every parameter, yet XOR still trains, and faster: the missing division acts as a learning rate four times larger. Bug 2 is flagged on `W1` and `b1` only, because the error is below the output layer; over five random seeds, training reached a worse loss on most and failed outright on one. Bug 3 is flagged on `b1` only and XOR still trains. The lesson: a network that learns is not evidence that its gradients are right. Only the check is.

</details>

## 7. Stretch: two moons

Generate a two-dimensional, two-class dataset that is not linearly separable (two interleaved half-circles), train the network on it, and plot the decision boundary. Vary the hidden size from 2 to 32 and describe how the boundary changes.
