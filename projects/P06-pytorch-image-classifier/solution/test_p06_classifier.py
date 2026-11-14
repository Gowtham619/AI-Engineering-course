import math

import pytest

torch = pytest.importorskip("torch")

from p06_classifier import (History, LinearBaseline, ResidualBlock, SmallResNet, accuracy,  # noqa: E402
                            augment, confusion_matrix, load_digits_data, most_confused_pairs,
                            normalize, per_class_accuracy, predict_logits, train, warmup_cosine,
                            worst_mistakes)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def data():
    d = load_digits_data()
    normalize(d)
    return d


# --- data ---------------------------------------------------------------------------------------

def test_splits_are_disjoint_and_normalized_with_training_statistics(data):
    assert (len(data.x_train), len(data.x_val), len(data.x_test)) == (1257, 270, 270)
    assert data.x_train.shape[1:] == (1, 8, 8) and data.y_train.dtype == torch.long
    assert data.x_train.mean().abs() < 1e-5 and data.x_train.std() == pytest.approx(1.0, abs=1e-3)
    assert data.x_test.mean().abs() > 1e-4          # the test set was scaled with the training set's numbers
    assert data.flip is False and len(data.classes) == 10


def test_augmentation_shifts_images_and_keeps_shapes(data):
    generator = torch.Generator().manual_seed(0)
    x = data.x_train[:64]
    out = augment(x, flip=False, generator=generator)
    assert out.shape == x.shape
    assert not torch.equal(out, x)
    unchanged = sum(torch.equal(a, b) for a, b in zip(out, x))
    assert 0 < unchanged < 30                       # about one in nine draws is "no shift"


def test_augmentation_flip_mirrors_about_half_the_images():
    x = torch.arange(4.0).repeat(200, 1, 4, 1)      # every row is 0 1 2 3
    out = augment(x, flip=True, generator=torch.Generator().manual_seed(0), max_shift=0)
    flipped = (out[:, 0, 0, 0] == 3).float().mean().item()
    assert 0.35 < flipped < 0.65


# --- model --------------------------------------------------------------------------------------

def test_model_handles_different_image_sizes_and_channel_counts():
    assert SmallResNet(1, 10)(torch.zeros(4, 1, 8, 8)).shape == (4, 10)
    assert SmallResNet(3, 10, width=16, stages=3)(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
    assert LinearBaseline(64, 10)(torch.zeros(4, 1, 8, 8)).shape == (4, 10)


def test_residual_block_preserves_shape():
    block = ResidualBlock(8)
    assert block(torch.randn(2, 8, 5, 5)).shape == (2, 8, 5, 5)


def test_each_stage_halves_the_image_and_doubles_the_channels():
    model = SmallResNet(3, 10, width=16, stages=3)
    assert model.features(torch.zeros(1, 3, 32, 32)).shape == (1, 64, 8, 8)


# --- schedule -----------------------------------------------------------------------------------

def test_warmup_cosine_schedule():
    rates = [warmup_cosine(step, total_steps=100, warmup_steps=10) for step in range(100)]
    assert rates[0] == pytest.approx(0.1) and rates[9] == pytest.approx(1.0)
    assert rates[10:] == sorted(rates[10:], reverse=True) and rates[-1] < 0.01
    assert rates[55] == pytest.approx(0.5, abs=0.01)


# --- training -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def trained(data, tmp_path_factory):
    torch.manual_seed(0)
    model = SmallResNet(1, 10, width=16)
    checkpoint = tmp_path_factory.mktemp("p06") / "model.pt"
    history = train(model, data, epochs=6, device=CPU, checkpoint=checkpoint)
    return model, history, checkpoint


def test_training_beats_the_linear_baseline(data, trained):
    model, history, _ = trained
    torch.manual_seed(0)
    baseline = LinearBaseline(64, 10)
    train(baseline, data, epochs=6, device=CPU, learning_rate=2e-2, use_augmentation=False)
    baseline_accuracy = accuracy(baseline, data.x_test, data.y_test, CPU)
    model_accuracy = accuracy(model, data.x_test, data.y_test, CPU)
    assert baseline_accuracy > 0.9                  # a real baseline, not a strawman
    assert model_accuracy > 0.96 and model_accuracy > baseline_accuracy


def test_history_and_learning_rate_schedule(trained):
    _, history, _ = trained
    assert len(history.train_loss) == len(history.val_accuracy) == 6
    assert history.train_loss[-1] < 0.3 * history.train_loss[0]
    assert history.learning_rate[0] == pytest.approx(3e-3, rel=0.05)     # warm-up finished after epoch 1
    assert history.learning_rate[-1] < 1e-5                              # decayed to nearly zero
    assert history.val_accuracy[history.best_epoch] == max(history.val_accuracy)


def test_model_ends_with_its_best_validation_weights(data, trained):
    model, history, _ = trained
    assert accuracy(model, data.x_val, data.y_val, CPU) == pytest.approx(max(history.val_accuracy))


def test_resuming_from_a_checkpoint_matches_an_uninterrupted_run(data, tmp_path):
    torch.manual_seed(0)
    straight = SmallResNet(1, 10, width=8)
    full = train(straight, data, epochs=4, device=CPU)

    # The same run, interrupted after its second epoch...
    torch.manual_seed(0)
    interrupted = SmallResNet(1, 10, width=8)
    partial = train(interrupted, data, epochs=4, device=CPU, checkpoint=tmp_path / "run.pt",
                    stop_after_epoch=1)
    assert len(partial.val_accuracy) == 2

    saved = torch.load(tmp_path / "run.pt", weights_only=False)
    assert saved["epoch"] == 1 and isinstance(saved["history"], History)
    assert set(saved) == {"model", "best_model", "optimizer", "scheduler", "history", "best_accuracy",
                          "epoch", "generator"}

    # ...and continued in a fresh process: a new model object, restored from the file.
    resumed = SmallResNet(1, 10, width=8)
    history = train(resumed, data, epochs=4, device=CPU, start=saved)
    assert len(history.val_accuracy) == 4
    assert history.val_accuracy == pytest.approx(full.val_accuracy)
    assert history.train_loss == pytest.approx(full.train_loss, rel=1e-4)
    assert history.learning_rate == pytest.approx(full.learning_rate)


# --- error analysis ---------------------------------------------------------------------------------

def test_confusion_matrix_and_per_class_accuracy():
    y_true = torch.tensor([0, 0, 0, 1, 1, 2])
    y_pred = torch.tensor([0, 0, 1, 1, 1, 0])
    matrix = confusion_matrix(y_true, y_pred, 3)
    assert matrix.tolist() == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert per_class_accuracy(matrix).tolist() == pytest.approx([2 / 3, 1.0, 0.0])
    pairs = most_confused_pairs(matrix, ["a", "b", "c"], k=5)
    assert set(pairs) == {("a", "b", 1), ("c", "a", 1)}        # only real confusions are listed


def test_worst_mistakes_are_wrong_and_sorted_by_loss():
    logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [3.0, 0.0], [0.2, 0.0], [9.0, 0.0]])
    y_true = torch.tensor([0, 1, 1, 1, 1])                      # the last three are wrong
    mistakes = worst_mistakes(logits, y_true, k=2)
    assert [m["index"] for m in mistakes] == [4, 2]             # most confidently wrong first
    assert mistakes[0]["confidence"] > 0.99 and mistakes[0]["predicted"] == 0
    assert mistakes[0]["loss"] > mistakes[1]["loss"]
    assert worst_mistakes(logits[:2], y_true[:2]) == []         # no mistakes, nothing to report


def test_error_analysis_on_the_trained_model(data, trained):
    model, _, _ = trained
    logits = predict_logits(model, data.x_test, CPU)
    matrix = confusion_matrix(data.y_test, logits.argmax(dim=1), 10)
    assert matrix.sum().item() == 270
    assert matrix.diag().sum().item() / 270 == pytest.approx(accuracy(model, data.x_test, data.y_test, CPU))
    for mistake in worst_mistakes(logits, data.y_test):
        assert mistake["true"] != mistake["predicted"]
        assert math.isfinite(mistake["loss"])
