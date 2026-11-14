import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F  # noqa: E402

from aicourse.tinygpt import estimate_loss  # noqa: E402
from distillation import (distillation_loss, new_student, sample_stories, setup, story_ok,  # noqa: E402
                          train_student, valid_rate)

SMALL = {"context": 48, "n_layer": 2, "n_head": 2, "d_model": 48}


def test_distillation_loss_is_zero_for_identical_logits_and_positive_otherwise():
    logits = torch.randn(4, 6, 20)
    assert distillation_loss(logits, logits).item() == pytest.approx(0.0, abs=1e-6)
    assert distillation_loss(logits, torch.randn(4, 6, 20)).item() > 0


def test_distillation_loss_matches_a_hand_computation():
    teacher, student = torch.tensor([[2.0, 0.0]]), torch.tensor([[0.0, 0.0]])
    p, q = torch.softmax(teacher, -1)[0], torch.tensor([0.5, 0.5])
    expected = (p * (p / q).log()).sum().item()
    assert distillation_loss(student, teacher, temperature=1.0).item() == pytest.approx(expected, abs=1e-6)


def test_temperature_exposes_the_teachers_small_probabilities():
    teacher = torch.tensor([[5.0, 2.0, 0.0]])
    cold, hot = torch.softmax(teacher, -1)[0], torch.softmax(teacher / 3, -1)[0]
    assert hot[1] / hot[0] > cold[1] / cold[0]                # the runner-up matters more when softened


def test_gradient_scale_is_comparable_across_temperatures():
    student = torch.randn(8, 20, requires_grad=True)
    teacher = torch.randn(8, 20)
    norms = []
    for t in (1.0, 4.0):
        student.grad = None
        distillation_loss(student, teacher, t).backward()
        norms.append(student.grad.norm().item())
    assert 0.3 < norms[1] / norms[0] < 3


def test_story_ok():
    good = "mia the cat lived in a town. one day she found a red ball. she gave it to her friend the dog."
    assert story_ok(good) and not story_ok(good.replace("she found", "he found")) and not story_ok(good[:-1])


@pytest.fixture(scope="module")
def world():
    teacher, tokenizer, few, val = setup(teacher_steps=800, n_stories=600, few=30, vocab_size=400, teacher_config=SMALL)
    return teacher, tokenizer, few, val


def test_sample_stories_returns_complete_lines(world):
    teacher, tokenizer, _, _ = world
    stories = sample_stories(teacher, tokenizer, 20)
    assert len(stories) == 20 and all("\n" not in s and s for s in stories)
    assert stories == sample_stories(teacher, tokenizer, 20)
    assert 0 <= valid_rate(teacher, tokenizer, n=10) <= 1


def test_soft_labels_help_a_student_with_little_data(world):
    teacher, tokenizer, few, val = world
    config = {"context": 48, "n_layer": 1, "n_head": 2, "d_model": 32}
    plain, taught = new_student(len(tokenizer), config), new_student(len(tokenizer), config)
    train_student(plain, few, steps=600)
    train_student(taught, few, steps=600, teacher=teacher)
    assert estimate_loss(taught, val) < estimate_loss(plain, val)
