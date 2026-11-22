import copy
import math

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from aicourse.tinytext import generate_stories  # noqa: E402
from p08_tuning import (IGNORE, Example, LoRALinear, add_lora, build, encode_example, evaluate, fine_tune,  # noqa: E402
                        follows_instruction, make_examples, mcnemar, parse_story, preference_pairs, qa_correct,
                        respond, response_log_prob, sft_batch, story_valid, train_dpo, trainable, wilson)

GOOD = ("mia the cat lived in a town. one day she found a red ball. mia was very happy. "
        "she gave it to her friend the dog. they laughed and went home for dinner.")


def test_strict_checker_accepts_every_real_story_and_rejects_broken_ones():
    assert all(story_valid(s) for s in generate_stories(300, seed=5).strip().split("\n"))
    assert story_valid(GOOD) and parse_story(GOOD)["name"] == {"mia"}
    for broken in (GOOD.replace("she found", "he found"),               # wrong pronoun
                   GOOD.replace("her friend", "his friend"),             # wrong possessive
                   GOOD.replace("mia was very happy", "tom was very happy"),
                   GOOD.replace("one day she found", "one day she founded"),
                   GOOD[:-1], "k" + GOOD, GOOD.replace(" they laughed", " max the bird. they laughed")):
        assert not story_valid(broken), broken


def test_follows_instruction_needs_the_requested_name_and_animal():
    ask = Example("story", "instruction: write a story about mia the cat. response:", "", "mia", "cat")
    assert follows_instruction(ask, GOOD)
    assert not follows_instruction(Example("story", "", "", "mia", "fox"), GOOD)
    assert not follows_instruction(Example("story", "", "", "tom", "cat"), GOOD)


def test_examples_and_encoding():
    examples = make_examples(generate_stories(200, seed=2).strip().split("\n"))
    kinds = [e.kind for e in examples]
    assert 0.35 < kinds.count("qa") / len(kinds) < 0.65
    for e in examples:
        assert e.prompt.startswith("instruction: ") and e.prompt.endswith("response:")
        assert (e.response.strip() in e.prompt) if e.kind == "qa" else follows_instruction(e, e.response.strip())
    assert qa_correct(Example("qa", "", " ball", "mia", "cat"), " ball")
    assert not qa_correct(Example("qa", "", " ball", "mia", "cat"), " the ball")


@pytest.fixture(scope="module")
def world():
    tokenizer, base, train, test = build(pretrain_steps=600, n_stories=600, vocab_size=400, n_train=300, n_test=60,
                                         config={"context": 112, "n_layer": 2, "n_head": 2, "d_model": 64})
    return tokenizer, base, train, test


def test_sft_batch_scores_only_the_response(world):
    tokenizer, _, train, _ = world
    x, y = sft_batch(tokenizer, train[:4])
    assert x.shape == y.shape
    ids, n_prompt = encode_example(tokenizer, train[0].prompt, train[0].response)
    assert (y[0, :n_prompt - 1] == IGNORE).all() and y[0, n_prompt - 1:len(ids) - 1].tolist() == ids[n_prompt:]


def test_lora_starts_as_the_base_and_trains_only_adapters(world):
    _, base, _, _ = world
    model = add_lora(copy.deepcopy(base))
    tokens = torch.randint(0, 100, (2, 12))
    assert torch.allclose(model(tokens)[0], base(tokens)[0], atol=1e-5)
    params = trainable(model)
    assert params and all(any(p is q for q in (m.A, m.B)) for p in params
                          for m in [next(m for m in model.modules() if isinstance(m, LoRALinear)
                                         and (p is m.A or p is m.B))])
    assert sum(p.numel() for p in params) == 2 * (4 * 8 * (64 + 64) + 8 * (64 + 256) + 8 * (256 + 64))
    assert isinstance(model.blocks[0].mlp.up, LoRALinear) and isinstance(model.blocks[0].attention.query, nn.Module)


def test_respond_marks_unfinished_output(world):
    tokenizer, base, _, test = world
    out = respond(base, tokenizer, [test[0].prompt], max_new_tokens=2)
    assert out[0].endswith("<unfinished>") or "\n" not in out[0]


def test_sft_then_dpo_improve_the_measured_behaviour(world):
    tokenizer, base, train, test = world
    before = evaluate(base, tokenizer, test, sampled_seeds=1)
    sft = add_lora(copy.deepcopy(base))
    losses = fine_tune(sft, tokenizer, train, steps=250)
    assert sum(losses[-20:]) / 20 < 0.5 * losses[0]
    after = evaluate(sft, tokenizer, test, sampled_seeds=1)
    assert sum(after["qa"]) > sum(before["qa"]) + 5
    assert sum(after["follows"]) > sum(before["follows"])

    pairs = preference_pairs(sft, tokenizer, train, samples=3)
    assert pairs and all(follows_instruction(next(e for e in train if e.prompt == p), c) for p, c, _ in pairs)
    dpo = copy.deepcopy(sft)
    with torch.no_grad():
        start = response_log_prob(dpo, tokenizer, [p for p, _, _ in pairs[:4]], [c for _, c, _ in pairs[:4]])
    dpo_losses = train_dpo(dpo, sft, tokenizer, pairs, steps=40)
    assert dpo_losses[0] == pytest.approx(math.log(2), abs=1e-3) and dpo_losses[-1] < dpo_losses[0]
    with torch.no_grad():
        end = response_log_prob(dpo, tokenizer, [p for p, _, _ in pairs[:4]], [c for _, c, _ in pairs[:4]])
    assert end.mean() > start.mean()                              # chosen responses became more likely


def test_statistics():
    low, high = wilson([True] * 85 + [False] * 15)
    assert low < 0.85 < high
    assert mcnemar([True] * 10, [True] * 10) == 1.0 and mcnemar([False] * 15, [True] * 15) < 1e-3
