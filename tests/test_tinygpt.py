import math

import pytest

torch = pytest.importorskip("torch")

from aicourse.tinygpt import (GPT, GPTConfig, estimate_loss, get_batch, learning_rate_at,  # noqa: E402
                              train_gpt)

CONFIG = GPTConfig(vocab_size=40, context=16, n_layer=2, n_head=2, d_model=32)


def make_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(CONFIG)


def test_shapes_and_initial_loss():
    model = make_model()
    tokens = torch.randint(0, 40, (3, 10))
    targets = torch.randint(0, 40, (3, 10))
    logits, loss = model(tokens, targets)
    assert logits.shape == (3, 10, 40)
    assert loss.item() == pytest.approx(math.log(40), abs=0.15)     # an untrained model guesses uniformly
    # With tied weights a token's own logit starts highest, so "predict the input" is easier than chance.
    assert model(tokens, tokens)[1].item() < loss.item()
    assert model(tokens)[1] is None and model.hidden(tokens).shape == (3, 10, 32)


def test_parameter_count_and_weight_tying():
    model = make_model()
    block = 4 * (32 * 32 + 32) + (32 * 128 + 128) + (128 * 32 + 32) + 4 * 32
    assert model.n_parameters() == 40 * 32 + 16 * 32 + 2 * block + 2 * 32
    assert model.head.weight is model.token_embedding.weight         # one matrix, used twice


def test_no_position_can_see_later_tokens():
    model = make_model().eval()
    tokens = torch.randint(0, 40, (1, 12))
    changed = tokens.clone()
    changed[0, 8:] = torch.randint(0, 40, (4,))
    a, b = model(tokens)[0], model(changed)[0]
    assert torch.allclose(a[0, :8], b[0, :8], atol=1e-5)
    assert not torch.allclose(a[0, 8:], b[0, 8:], atol=1e-5)


def test_context_limit_and_config_validation():
    model = make_model()
    with pytest.raises(ValueError):
        model(torch.zeros(1, 17, dtype=torch.long))
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=10, d_model=30, n_head=4)


def test_get_batch_targets_are_inputs_shifted_by_one():
    data = torch.arange(100)
    x, y = get_batch(data, context=8, batch_size=4, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_generate_extends_the_prompt_and_is_reproducible():
    model = make_model()
    prompt = torch.tensor([[1, 2, 3]])
    a = model.generate(prompt, 10, generator=torch.Generator().manual_seed(1))
    b = model.generate(prompt, 10, generator=torch.Generator().manual_seed(1))
    assert a.shape == (1, 13) and torch.equal(a[:, :3], prompt) and torch.equal(a, b)
    assert not torch.equal(a, model.generate(prompt, 10, generator=torch.Generator().manual_seed(2)))


def test_temperature_zero_is_greedy_and_top_k_restricts_choices():
    model = make_model()
    prompt = torch.tensor([[5, 6]])
    greedy = model.generate(prompt, 5, temperature=0)
    assert torch.equal(greedy, model.generate(prompt, 5, temperature=0))
    assert greedy[0, 2].item() == model(prompt)[0][0, -1].argmax().item()
    best = model(prompt)[0][0, -1].argmax().item()
    draws = {model.generate(prompt, 1, top_k=1, generator=torch.Generator().manual_seed(s))[0, -1].item()
             for s in range(10)}
    assert draws == {best}                                           # top-1 sampling is greedy


def test_generate_works_past_the_context_length_and_stops_on_a_stop_token():
    model = make_model()
    long = model.generate(torch.tensor([[1]]), 40, generator=torch.Generator().manual_seed(0))
    assert long.shape == (1, 41)                                     # it slides a window of 16
    first = model.generate(torch.tensor([[1]]), 1, temperature=0)[0, -1].item()
    stopped = model.generate(torch.tensor([[1]]), 20, temperature=0, stop_token=first)
    assert stopped.shape == (1, 2)


def test_learning_rate_schedule():
    rates = [learning_rate_at(step, 1000, peak=1.0, warmup_steps=100) for step in range(1000)]
    assert rates[0] == pytest.approx(0.01) and rates[99] == pytest.approx(1.0)
    assert rates[100:] == sorted(rates[100:], reverse=True)
    assert rates[-1] == pytest.approx(0.1, abs=0.01)                 # decays to a tenth of the peak


def test_training_memorizes_a_repeating_pattern():
    data = torch.arange(10).repeat(200)                              # 0 1 2 ... 9 0 1 2 ...
    model = make_model()
    seen = []
    history = train_gpt(model, data, data, steps=200, eval_every=100,
                        on_eval=lambda step, m: seen.append(step))
    assert seen == [100, 200] and history["step"] == [100, 200]
    assert history["val_loss"][-1] < 0.05 and estimate_loss(model, data) < 0.05
    out = model.generate(torch.tensor([[3, 4, 5]]), 6, temperature=0)
    assert out[0].tolist() == [3, 4, 5, 6, 7, 8, 9, 0, 1]
