import copy

import pytest

torch = pytest.importorskip("torch")

from aicourse.tinygpt import estimate_loss  # noqa: E402
from fine_tuning import fine_tune, make_dataset, pretrain  # noqa: E402
from fine_tuning_solutions import (fine_tune_with_replay, lora_fraction, lora_parameters,  # noqa: E402
                                   rank_sweep, tuning_memory_gb)


def test_lora_parameter_arithmetic():
    assert lora_parameters(4096, 4096, 8) == 65_536
    assert lora_fraction(4096, 32, 8, 4, 8e9) == pytest.approx(32 * 4 * 65_536 / 8e9)
    assert lora_fraction(96, 3, 8, 4, 391_008) == pytest.approx(18_432 / 391_008)


def test_tuning_memory():
    assert tuning_memory_gb(8e9, 1.0) == pytest.approx(16 + 96)
    assert tuning_memory_gb(8e9, 0.0, weight_bits=4) == pytest.approx(4.0)
    assert tuning_memory_gb(8e9, 0.001) < 0.2 * tuning_memory_gb(8e9, 1.0)


@pytest.fixture(scope="module")
def setup():
    base, tokenizer, story_val, stories = pretrain(steps=400, n_stories=500, vocab_size=400,
                                                   config={"context": 64, "n_layer": 2, "n_head": 2, "d_model": 48})
    return base, tokenizer, story_val, make_dataset(stories)


def test_rank_sweep_reports_growing_adapters(setup):
    base, tokenizer, _, examples = setup
    rows = rank_sweep(base, tokenizer, examples[:60], examples[60:90], ranks=(1, 4), steps=30)
    assert [r for r, _, _ in rows] == [1, 4] and rows[1][1] == 4 * rows[0][1]
    assert all(0 <= score <= 1 for _, _, score in rows)


def test_replay_reduces_forgetting(setup):
    base, tokenizer, story_val, examples = setup
    plain, replayed = copy.deepcopy(base), copy.deepcopy(base)
    fine_tune(plain, tokenizer, examples[:100], steps=120, learning_rate=1e-3)
    fine_tune_with_replay(replayed, tokenizer, examples[:100], story_val, steps=120)
    assert estimate_loss(replayed, story_val) < 0.5 * estimate_loss(plain, story_val)
