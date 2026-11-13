# 4.6 Neural networks in PyTorch

**Time:** about 4 hours. **Prerequisites:** 4.5, project P05. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Create and manipulate tensors, and move them between devices
- Define a model as an `nn.Module`
- Write the standard training and evaluation loops
- Use data loaders, train and eval modes, and checkpoints correctly

## Why it matters

PyTorch is the framework nearly all current AI research and most production deep learning is written in. Hugging Face Transformers, the model implementations you will read, the fine-tuning scripts you will run and the inference servers of Track 12 are all PyTorch. You do not need to master all of it, but you need to read it fluently and write a correct training loop without looking anything up.

You already know what it does. Lesson 4.5 and project P05 built its core. This lesson maps each piece you wrote to its PyTorch name.

## Concept

### What you built, and what PyTorch calls it

| You built | PyTorch |
|---|---|
| `Tensor` wrapping a NumPy array | `torch.Tensor` |
| `.grad`, `.backward()` | The same |
| `Linear` with weight and bias | `nn.Linear` |
| `MLP` with `.parameters()` | A subclass of `nn.Module` |
| `cross_entropy(logits, targets)` | `nn.CrossEntropyLoss()` |
| `Adam(parameters, lr)` with `zero_grad()` and `step()` | `torch.optim.Adam` / `AdamW` |
| Shuffling and slicing batches by hand | `Dataset` and `DataLoader` |

What PyTorch adds: GPU execution, hundreds of operations, and years of optimization.

### Tensors

A tensor is a NumPy array that can live on a GPU and track gradients.

```python
a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
a.shape                 # torch.Size([2, 2])
a.dtype                 # torch.float32
a @ a                   # matrix multiplication
a.sum(dim=0)            # `dim` is NumPy's `axis`
a.numpy()               # to NumPy (shares memory on the CPU)
torch.from_numpy(arr)   # from NumPy
```

Everything from lesson 1.8 carries over: indexing, broadcasting, vectorization. Three differences matter:

- **Default precision is 32-bit float**, not NumPy's 64-bit. Converting a NumPy array keeps its 64-bit type, and mixing the two raises an error. Convert explicitly: `torch.tensor(x, dtype=torch.float32)`.
- **Labels for classification must be 64-bit integers** (`torch.long`).
- **Tensors have a device.** An operation on tensors that live on different devices is an error.

### Devices

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
x = x.to(device)
```

The model and every batch must be on the same device. `cuda` is an NVIDIA GPU; `mps` is Apple Silicon's GPU. GPUs pay off for large models and large batches. For the tiny network in this lesson, the CPU is faster, because the overhead of sending small operations to the GPU exceeds the work itself.

### Autograd

```python
w = torch.tensor(3.0, requires_grad=True)
loss = w * w
loss.backward()
w.grad                  # tensor(6.)
```

`requires_grad=True` marks a tensor as something to differentiate with respect to. Parameters of a model have it set automatically. The rest is lesson 4.5: gradients accumulate, so they must be zeroed; `torch.no_grad()` switches recording off; `.detach()` cuts a tensor out of the graph; `.item()` turns a one-element tensor into a Python number.

### Modules

A model is a class that inherits from `nn.Module`, creates its layers in `__init__`, and defines the computation in `forward`:

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(64, 32)
        self.out = nn.Linear(32, 10)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(x)))

model = MLP()
logits = model(x)            # calls forward
```

The key service `nn.Module` provides: **any layer or `nn.Parameter` assigned as an attribute is registered automatically**. That is how `model.parameters()` finds every weight, `model.to(device)` moves them all, and `model.state_dict()` saves them all. `nn.Sequential` chains layers when the forward pass is a straight line.

Always call `model(x)`, not `model.forward(x)`.

### Losses

`nn.CrossEntropyLoss` takes **raw logits** and integer class labels. It applies log-softmax internally, the fused stable form you wrote in P05. Do not apply softmax yourself before it; that silently computes the wrong loss and trains badly.

For regression, `nn.MSELoss`. For a single yes/no output, `nn.BCEWithLogitsLoss`, which also takes logits.

### Data loading

A `Dataset` returns one example by index. A `DataLoader` wraps it and produces shuffled mini-batches:

```python
dataset = TensorDataset(x_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
for x, y in loader:
    ...
```

Shuffle the training data every epoch. Do not shuffle validation or test data; there is no benefit, and a fixed order makes results comparable.

### The training loop

```python
model.train()
for x, y in train_loader:
    x, y = x.to(device), y.to(device)
    loss = loss_fn(model(x), y)        # 1. forward
    optimizer.zero_grad()              # 2. clear old gradients
    loss.backward()                    # 3. backward
    optimizer.step()                   # 4. update
```

The four steps from lesson 4.5. This loop, with small variations, is in every training script that exists.

### The evaluation loop

```python
model.eval()
with torch.no_grad():
    for x, y in val_loader:
        logits = model(x.to(device))
        ...
```

Two separate switches, and you need both:

- **`model.eval()`** changes the *behaviour* of certain layers: dropout stops dropping, and batch normalization uses its stored statistics (lesson 4.7). `model.train()` switches back.
- **`torch.no_grad()`** stops gradient *recording*, saving memory and time.

Forgetting `model.eval()` is one of the most common bugs in deep learning. Evaluation results become random and worse, because dropout is still removing activations.

### Saving and loading

Save the **state dict**, the dictionary of parameter tensors, not the model object:

```python
torch.save(model.state_dict(), "model.pt")

model = MLP()                                    # rebuild the architecture first
model.load_state_dict(torch.load("model.pt", weights_only=True))
```

The file contains numbers only. To load it, you construct the same architecture and fill it in. A mismatch in layer sizes is an error, which is the behaviour you want.

Keep the weights from the epoch with the **best validation loss**, not the last epoch.

## Build it from scratch

[pytorch_basics.py](pytorch_basics.py), tested in [test_pytorch_basics.py](test_pytorch_basics.py). It trains the same 64-64-32-10 network as project P05, on the same digits:

```bash
uv run --group dl python tracks/04-ml-and-deep-learning/lessons/06-neural-networks-in-pytorch/pytorch_basics.py
```

```
device: mps; 6,570 parameters
  epoch  1: train loss 1.791, val loss 0.881, val accuracy 79.3%
  epoch  5: train loss 0.228, val loss 0.143, val accuracy 95.9%
  epoch 10: train loss 0.121, val loss 0.086, val accuracy 97.0%
  epoch 20: train loss 0.074, val loss 0.120, val accuracy 95.9%
test accuracy: 98.5%
```

Look at epochs 10 and 20. Training loss kept falling, from 0.121 to 0.074, while validation loss *rose* from 0.086 to 0.120. That is the overfitting signature from lesson 4.4, appearing in a real run. `fit` handles it by keeping a copy of the weights whenever validation loss reaches a new low and restoring them at the end:

```python
if val_loss < best_loss:
    best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
...
model.load_state_dict(best_state)
```

The `deepcopy` matters. `state_dict()` returns references to the live tensors, which keep changing as training continues; without the copy you would "restore" the final weights.

The model itself is a few lines:

```python
class MLP(nn.Module):
    def __init__(self, sizes, dropout=0.0):
        super().__init__()
        layers = []
        for n_in, n_out in zip(sizes[:-2], sizes[1:-1]):
            layers += [nn.Linear(n_in, n_out), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
```

Tests worth reading:

- `test_autograd_matches_the_hand_calculation` runs lesson 3.4's graph and gets −24, 16, 8, for the third time in this course.
- `test_dropout_is_random_in_train_mode_and_off_in_eval_mode` shows that the same input gives different outputs in train mode and identical ones in eval mode.
- `test_checkpoint_round_trip` saves and reloads, and confirms that loading into a different architecture raises an error.

## In production

- **Mixed precision** (`torch.autocast`) runs most operations in 16-bit floats on GPUs for roughly double the speed and half the memory.
- **`torch.compile`** optimizes a model's execution.
- **Gradient accumulation**: call `backward()` on several small batches before one `step()` to simulate a larger batch when memory is short.
- **`DataLoader(num_workers=…, pin_memory=True)`** loads data in background processes; essential for image and audio pipelines.
- **Hugging Face `Trainer`**, **PyTorch Lightning** and **Accelerate** wrap this loop with logging, checkpointing, multi-GPU support and mixed precision. Use them for real work, and understand the loop underneath.
- **`safetensors`** is the preferred format for sharing weights. Loading an untrusted `.pt` file can execute code, which is why `weights_only=True` exists.
- For full reproducibility on GPUs, seed everything and enable deterministic algorithms, at some cost in speed.

## Pitfalls

- **Forgetting `model.eval()`** before evaluation or inference, or `model.train()` after it.
- **Forgetting `optimizer.zero_grad()`.**
- **Applying softmax before `CrossEntropyLoss`.**
- **Tensors on different devices.** "Expected all tensors to be on the same device."
- **Wrong dtypes**: 64-bit floats from NumPy fed to a 32-bit model; labels that are not `long`.
- **Accumulating `loss` instead of `loss.item()`**, which keeps every graph alive and exhausts memory.
- **Saving the last epoch** instead of the best.
- **Shape mismatches hidden by broadcasting.** A target of shape `(n,)` against predictions of shape `(n, 1)` broadcasts to `(n, n)` in a regression loss, with no error and a model that learns nothing useful.
- **`nn.Linear`'s weight shape** is `(outputs, inputs)`, the transpose of this course's convention.
- **Benchmarking on a GPU without synchronizing.** GPU calls return before the work finishes.

## Exercises

See [exercises.md](exercises.md). Solutions: [pytorch_basics_solutions.py](pytorch_basics_solutions.py).

## Quiz

1. What are the four steps inside the training loop?
2. What is the difference between `model.eval()` and `torch.no_grad()`?
3. Why does `CrossEntropyLoss` take logits and not probabilities?
4. How does `model.parameters()` know which tensors belong to the model?
5. What do you save to disk, and what must you do before loading it?
6. Training loss is falling and validation loss is rising. Which weights do you keep?

<details>
<summary>Answers</summary>

1. Forward pass and loss, zero the gradients, backward pass, optimizer step.
2. `eval()` changes how layers such as dropout and batch normalization behave; `no_grad()` stops gradients being recorded. Evaluation needs both.
3. It applies log-softmax itself in a numerically stable fused form; applying softmax first would do it twice.
4. `nn.Module` registers every layer or `nn.Parameter` assigned as an attribute.
5. The state dict. Construct a model with the same architecture, then load the state dict into it.
6. Those from the epoch with the lowest validation loss.

</details>

## Interview questions

1. **Write a PyTorch training loop.** Device placement, train mode, forward, loss, `zero_grad`, `backward`, `step`; then an eval loop with `eval()` and `no_grad()`; mention checkpointing the best model.
2. **What does `model.eval()` do?** Switches dropout off and makes normalization layers use running statistics; it does not disable gradients.
3. **Why does my loss not decrease?** Check the learning rate, that gradients are zeroed, that the loss gets logits and correct label types, that parameters are passed to the optimizer, and that the model can overfit a single batch.
4. **`state_dict` versus saving the whole model.** The state dict is portable and safe; pickling the whole object ties the file to the code's exact class definitions and can execute code on load.
5. **How do you move training to a GPU, and what goes wrong?** `.to(device)` on the model and on every batch; device mismatches, running out of memory, and unsynchronized timing.
6. **Why keep the best checkpoint rather than the last?** Later epochs may overfit; validation loss identifies the point of best generalization.
