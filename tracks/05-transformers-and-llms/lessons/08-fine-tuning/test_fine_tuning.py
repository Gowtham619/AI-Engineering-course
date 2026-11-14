import copy
import random

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from aicourse.tinygpt import estimate_loss  # noqa: E402
from fine_tuning import (IGNORE, LoRALinear, accuracy, add_lora, count_parameters, encode_batch,  # noqa: E402
                         fine_tune, lora_state, make_dataset, make_example, merge_lora, pretrain)


@pytest.fixture(scope="module")
def setup():
    base, tokenizer, story_val, stories = pretrain(steps=500, n_stories=600, vocab_size=400,
                                                   config={"context": 64, "n_layer": 2, "n_head": 2, "d_model": 48})
    return base, tokenizer, story_val, make_dataset(stories)


def test_make_example_answers_are_in_the_prompt():
    story = "once there was a fox named mia who lived in a town. one day she found a red ball. mia was happy."
    seen = set()
    for seed in range(20):
        prompt, answer = make_example(story, random.Random(seed))
        assert prompt.endswith("answer:") and answer.strip() in prompt and answer.startswith(" ")
        seen.add(answer)
    assert seen == {" mia", " ball", " town"}
    assert make_example("nothing useful here. at all.", random.Random(0)) is None


def test_encode_batch_masks_the_prompt_and_the_padding(setup):
    _, tokenizer, _, examples = setup
    short, long = sorted(examples[:8], key=lambda e: len(tokenizer.encode(e[0])))[::7]
    x, y = encode_batch(tokenizer, [short, long], context=64)
    assert x.shape == y.shape
    answer = tokenizer.encode(short[1]) + tokenizer.encode("\n")
    scored = y[0][y[0] != IGNORE].tolist()
    assert scored == answer                                         # only the answer and the end marker count
    n_prompt = len(tokenizer.encode(short[0]))
    assert (y[0, :n_prompt - 1] == IGNORE).all() and (y[0, n_prompt - 1 + len(answer):] == IGNORE).all()
    _, whole = encode_batch(tokenizer, [short], context=64, answer_only=False)
    assert (whole != IGNORE).all() and whole[0].tolist() == (tokenizer.encode(short[0]) + answer)[1:]


def test_lora_layer_starts_as_the_base_layer_and_trains_only_the_adapter():
    torch.manual_seed(0)
    base = nn.Linear(16, 12)
    layer = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(5, 16)
    assert torch.allclose(layer(x), base(x))                        # B is zero
    assert [n for n, p in layer.named_parameters() if p.requires_grad] == ["A", "B"]
    assert layer.A.shape == (4, 16) and layer.B.shape == (12, 4)
    layer(x).sum().backward()
    assert layer.B.grad.abs().sum() > 0 and base.weight.grad is None


def test_merging_gives_the_same_function_in_a_plain_layer():
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(16, 12), r=4)
    nn.init.normal_(layer.B)
    x = torch.randn(5, 16)
    merged = layer.merged()
    assert isinstance(merged, nn.Linear) and torch.allclose(merged(x), layer(x), atol=1e-5)
    assert torch.linalg.matrix_rank(merged.weight - layer.base.weight) == 4      # the update has rank r


def test_add_lora_freezes_everything_else(setup):
    base = setup[0]
    model = add_lora(copy.deepcopy(base), r=4, targets=("query", "value"))
    trainable, total = count_parameters(model)
    d, layers = base.config.d_model, base.config.n_layer
    assert trainable == layers * 2 * (4 * d + 4 * d)
    assert total == base.n_parameters() + trainable
    assert set(lora_state(model)) == {f"blocks.{i}.attention.{n}.{m}" for i in range(layers)
                                      for n in ("query", "value") for m in ("A", "B")}
    tokens = torch.randint(0, 100, (2, 10))
    assert torch.allclose(model(tokens)[0], base(tokens)[0], atol=1e-5)          # unchanged until trained


def test_lora_fine_tuning_learns_the_task_and_leaves_the_base_weights_alone(setup):
    base, tokenizer, story_val, examples = setup
    train, test = examples[:150], examples[150:230]
    assert accuracy(base, tokenizer, test) < 0.05                   # the base model has never seen the format
    model = add_lora(copy.deepcopy(base))
    before = {n: p.clone() for n, p in model.named_parameters() if not n.endswith((".A", ".B"))}
    losses = fine_tune(model, tokenizer, train, steps=250, learning_rate=3e-3)
    assert sum(losses[-20:]) < 0.5 * sum(losses[:20])
    assert accuracy(model, tokenizer, test) > 0.3
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters() if n in before)
    tuned = accuracy(model, tokenizer, test)
    merged = merge_lora(model)
    assert count_parameters(merged)[1] == base.n_parameters()
    assert accuracy(merged, tokenizer, test) == tuned


def test_full_fine_tuning_forgets_the_original_task(setup):
    base, tokenizer, story_val, examples = setup
    model = copy.deepcopy(base)
    fine_tune(model, tokenizer, examples[:150], steps=250, learning_rate=1e-3)
    assert estimate_loss(model, story_val) > 2 * estimate_loss(base, story_val)
