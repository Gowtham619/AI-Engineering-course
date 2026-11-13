import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from pytorch_basics import (MLP, count_parameters, evaluate, fit, load_checkpoint,  # noqa: E402
                            load_digits_split, make_loader, pick_device, save_checkpoint, set_seed,
                            train_one_epoch)

CPU = torch.device("cpu")


def test_tensors_behave_like_numpy_arrays():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert a.shape == (2, 2) and a.dtype == torch.float32
    assert (a @ a).tolist() == [[7.0, 10.0], [15.0, 22.0]]
    assert a.sum(dim=0).tolist() == [4.0, 6.0]                 # `dim` is NumPy's `axis`
    assert np.array_equal(a.numpy(), np.array([[1, 2], [3, 4]], dtype=np.float32))
    assert torch.from_numpy(np.ones(3)).dtype == torch.float64  # NumPy's default precision carries over


def test_autograd_matches_the_hand_calculation():
    a = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(-3.0, requires_grad=True)
    c = torch.tensor(10.0, requires_grad=True)
    loss = (a * b + c) ** 2
    loss.backward()
    assert (a.grad.item(), b.grad.item(), c.grad.item()) == (-24.0, 16.0, 8.0)


def test_gradients_accumulate_and_no_grad_records_nothing():
    w = torch.tensor(3.0, requires_grad=True)
    (w * w).backward()
    (w * w).backward()
    assert w.grad.item() == 12.0                     # 6 + 6: not cleared between calls
    w.grad.zero_()
    assert w.grad.item() == 0.0
    with torch.no_grad():
        y = w * w
    assert not y.requires_grad and y.grad_fn is None
    assert (w * w).grad_fn is not None and not (w * w).detach().requires_grad


def test_module_finds_all_its_parameters():
    model = MLP([64, 64, 32, 10])
    assert count_parameters(model) == 64 * 64 + 64 + 64 * 32 + 32 + 32 * 10 + 10 == 6570
    names = [name for name, _ in model.named_parameters()]
    assert names[0] == "net.0.weight" and len(names) == 6
    assert model(torch.zeros(5, 64)).shape == (5, 10)
    assert nn.Linear(64, 32).weight.shape == (32, 64)       # stored as (outputs, inputs)


def test_cross_entropy_loss_takes_logits():
    logits = torch.tensor([[2.0, 1.0, 0.1]])
    target = torch.tensor([0])
    probabilities = torch.softmax(logits, dim=1)
    assert nn.CrossEntropyLoss()(logits, target).item() == pytest.approx(-torch.log(probabilities[0, 0]).item())


def test_data_loader_batches_and_shuffles():
    x, y = np.arange(20, dtype=np.float32).reshape(10, 2), np.arange(10)
    batches = list(make_loader(x, y, batch_size=4, shuffle=False))
    assert [len(b[1]) for b in batches] == [4, 4, 2]
    assert batches[0][0].dtype == torch.float32 and batches[0][1].dtype == torch.long
    assert batches[0][1].tolist() == [0, 1, 2, 3]
    set_seed(0)
    shuffled = torch.cat([b[1] for b in make_loader(x, y, batch_size=4, shuffle=True)]).tolist()
    assert shuffled != list(range(10)) and sorted(shuffled) == list(range(10))


def test_dropout_is_random_in_train_mode_and_off_in_eval_mode():
    set_seed(0)
    model = MLP([8, 32, 3], dropout=0.5)
    x = torch.ones(4, 8)
    model.train()
    assert not torch.equal(model(x), model(x))       # a different random mask each call
    model.eval()
    assert torch.equal(model(x), model(x))           # deterministic


@pytest.fixture(scope="module")
def loaders():
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_digits_split()
    set_seed(0)
    return (make_loader(x_train, y_train, 32, shuffle=True), make_loader(x_val, y_val, 256, False),
            make_loader(x_test, y_test, 256, False))


def test_one_epoch_lowers_the_loss_and_evaluate_changes_nothing(loaders):
    train_loader, val_loader, _ = loaders
    set_seed(1)
    model = MLP([64, 32, 10])
    loss_fn = nn.CrossEntropyLoss()
    before, accuracy_before = evaluate(model, val_loader, loss_fn, CPU)
    assert before == pytest.approx(np.log(10), abs=0.25) and accuracy_before < 0.3   # untrained: chance
    weights = model.net[0].weight.clone()
    evaluate(model, val_loader, loss_fn, CPU)
    assert torch.equal(weights, model.net[0].weight)             # evaluation does not train
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    train_one_epoch(model, train_loader, loss_fn, optimizer, CPU)
    assert evaluate(model, val_loader, loss_fn, CPU)[0] < 0.6 * before


def test_fit_reaches_95_percent_and_keeps_the_best_epoch(loaders):
    train_loader, val_loader, test_loader = loaders
    set_seed(0)
    model = MLP([64, 64, 32, 10], dropout=0.1)
    history = fit(model, train_loader, val_loader, epochs=12, learning_rate=5e-3)
    assert len(history["val_loss"]) == 12
    loss_fn = nn.CrossEntropyLoss()
    val_loss, _ = evaluate(model, val_loader, loss_fn, CPU)
    assert val_loss == pytest.approx(min(history["val_loss"]), abs=1e-6)   # best weights restored
    assert evaluate(model, test_loader, loss_fn, CPU)[1] >= 0.95


def test_checkpoint_round_trip(tmp_path):
    set_seed(0)
    model = MLP([64, 16, 10])
    save_checkpoint(model, tmp_path / "model.pt", epoch=7)
    restored = MLP([64, 16, 10])
    x = torch.rand(3, 64)
    assert not torch.equal(model(x), restored(x))             # different random weights
    checkpoint = load_checkpoint(restored, tmp_path / "model.pt")
    assert torch.equal(model(x), restored(x)) and checkpoint["epoch"] == 7
    with pytest.raises(RuntimeError):
        load_checkpoint(MLP([64, 8, 10]), tmp_path / "model.pt")   # the architecture must match


def test_same_seed_gives_the_same_weights():
    set_seed(3)
    a = MLP([4, 5, 2]).net[0].weight.clone()
    set_seed(3)
    assert torch.equal(a, MLP([4, 5, 2]).net[0].weight)
    assert pick_device().type in ("cpu", "cuda", "mps")
