import copy
import math
import random

import pytest

torch = pytest.importorskip("torch")

from preference_tuning import (RewardModel, annotator_prefers_first, comparison_accuracy,  # noqa: E402
                               decode_batch, dpo_loss, encode_responses, is_happy, make_comparisons, make_dpo_pairs, measure,
                               pad, policy_gradient, sample_batch, sequence_log_prob, setup, train_dpo,
                               train_reward_model)

HAPPY = "mia the cat lived in a town. one day she found a red ball. mia was very happy."
PROUD = "tom the dog lived in a farm. one day he found a old key. tom was very proud."


@pytest.fixture(scope="module")
def world():
    return setup(steps=500, n_stories=600, vocab_size=400, config={"context": 64, "n_layer": 2, "n_head": 2, "d_model": 48})


def test_annotator_follows_the_rule_with_noise():
    rng = random.Random(0)
    assert all(annotator_prefers_first(HAPPY, PROUD, rng, noise=0.0) for _ in range(20))
    assert not any(annotator_prefers_first(PROUD, HAPPY, rng, noise=0.0) for _ in range(20))
    noisy = sum(annotator_prefers_first(HAPPY, PROUD, rng, noise=0.2) for _ in range(2000)) / 2000
    assert noisy == pytest.approx(0.8, abs=0.04)
    ties = sum(annotator_prefers_first(PROUD, PROUD, rng, noise=0.0) for _ in range(2000)) / 2000
    assert ties == pytest.approx(0.5, abs=0.05)


def test_make_comparisons_puts_the_preferred_story_first():
    pairs = make_comparisons([HAPPY, PROUD], 50, noise=0.0)
    assert len(pairs) == 50 and all(a == HAPPY and b == PROUD for a, b in pairs)


def test_pad_and_sequence_log_prob(world):
    base = world[0]
    tokens, mask = pad([[5, 6, 7], [5, 6]])
    assert tokens.tolist() == [[5, 6, 7], [5, 6, 0]] and mask.tolist() == [[True, True, True], [True, True, False]]
    with torch.no_grad():
        scores = sequence_log_prob(base, tokens, mask)
        alone = sequence_log_prob(base, torch.tensor([[5, 6]]), torch.tensor([[True, True]]))
        step = torch.log_softmax(base(torch.tensor([[5]]))[0][0, -1], dim=-1)[6]
    assert scores[1].item() == pytest.approx(alone.item(), abs=1e-5)       # padding does not change the score
    assert alone.item() == pytest.approx(step.item(), abs=1e-5)            # one scored token: log p(6 | 5)
    assert scores[0] < scores[1]                                           # a longer sequence is less probable


def test_sample_batch_masks_everything_after_the_story_ends(world):
    base, tokenizer = world[0], world[1]
    newline = tokenizer.encode("\n")[0]
    tokens, mask = sample_batch(base, newline, 6, torch.Generator().manual_seed(0))
    for row, keep in zip(tokens.tolist(), mask.tolist()):
        kept = [t for t, m in zip(row, keep) if m]
        assert kept[0] == newline and kept[1:].count(newline) <= 1
        if newline in kept[1:]:
            assert kept[-1] == newline
    stories = decode_batch(tokenizer, tokens, mask)
    assert len(stories) == 6 and all("\n" not in s for s in stories)


def test_reward_model_learns_the_preference_from_noisy_comparisons(world):
    base, tokenizer, train_stories, val_stories = world
    torch.manual_seed(0)
    reward_model = RewardModel(base)
    train_reward_model(reward_model, tokenizer, make_comparisons(train_stories, 600), steps=150)
    clean = make_comparisons(val_stories, 200, seed=1, noise=0.0)
    decisive = [(a, b) for a, b in clean if is_happy(a) != is_happy(b)]
    assert comparison_accuracy(reward_model, tokenizer, decisive) > 0.75      # from 10%-noisy labels, small model
    with torch.no_grad():
        scores = reward_model.score(tokenizer, [HAPPY, HAPPY.replace("happy", "proud")])
    assert scores[0] > scores[1]


def test_dpo_loss_values():
    zero = torch.zeros(4)
    assert dpo_loss(zero, zero, zero, zero).item() == pytest.approx(math.log(2))      # no preference yet
    better = dpo_loss(zero + 2, zero - 2, zero, zero, beta=1.0)
    worse = dpo_loss(zero - 2, zero + 2, zero, zero, beta=1.0)
    assert better < math.log(2) < worse
    # Only the change relative to the reference counts.
    assert dpo_loss(zero + 3, zero + 1, zero + 3, zero + 1).item() == pytest.approx(math.log(2))


def test_encode_responses_scores_only_the_response(world):
    tokenizer = world[1]
    tokens, mask = encode_responses(tokenizer, ["mia the cat."], [" she was happy."], context=64)
    n_prompt = len(tokenizer.encode("mia the cat."))
    assert not mask[0, :n_prompt].any() and mask[0, n_prompt:].all()
    assert tokenizer.decode(tokens[0, n_prompt:].tolist()) == " she was happy.\n"


def test_policy_gradient_raises_the_reward_it_is_given(world):
    base, tokenizer, train_stories, _ = world
    torch.manual_seed(0)
    reward_model = RewardModel(base)
    train_reward_model(reward_model, tokenizer, make_comparisons(train_stories, 600), steps=150)
    policy = copy.deepcopy(base)
    history = policy_gradient(policy, base, reward_model, tokenizer, steps=60, kl_weight=0.1)
    # It optimizes the reward model's score. Whether that is what the annotators wanted depends on
    # how good the reward model is; with this small one the policy finds ways to score well without it.
    assert sum(history[-10:]) > sum(history[:10]) + 1.0
    assert set(measure(policy, tokenizer, n=20)) == {"happy", "valid", "distinct"}


def test_dpo_raises_the_preferred_behaviour(world):
    base, tokenizer, train_stories, _ = world
    triples = make_dpo_pairs(base, tokenizer, train_stories, n_prompts=150)
    assert len(triples) > 30
    assert all(is_happy(chosen) and not is_happy(rejected) for _, chosen, rejected in triples)
    policy = copy.deepcopy(base)
    losses = train_dpo(policy, base, tokenizer, triples, steps=60)
    assert losses[0] == pytest.approx(math.log(2), abs=1e-4) and losses[-1] < losses[0]
    assert measure(policy, tokenizer, n=100)["happy"] > measure(base, tokenizer, n=100)["happy"] + 0.1
