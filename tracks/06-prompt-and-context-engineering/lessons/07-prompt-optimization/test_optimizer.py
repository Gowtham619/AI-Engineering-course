import pytest

from aicourse.simllm import SimLLM
from optimizer import (PARTS, Config, Scorer, greedy_search, random_search, render, select_examples, split)


@pytest.fixture(scope="module")
def data():
    train, dev, test = split(n_train=120, n_dev=60, n_test=150)
    return train, dev, test, {t.id: t for t in train}


def test_split_is_disjoint_and_reproducible(data):
    train, dev, test, _ = data
    ids = [t.id for t in train + dev + test]
    assert len(ids) == len(set(ids)) and split(120, 60, 150)[0] == train


def test_render_includes_exactly_the_chosen_parts(data):
    train, _, _, pool = data
    text = render(Config(frozenset({"null_rule"}), only_json=True, examples=(train[0].id,)), pool)
    assert PARTS["null_rule"] in text and PARTS["definitions"] not in text and PARTS["role"] not in text
    assert train[0].text in text and text.endswith("no other text.")
    assert render(Config(), pool).count("\n\n") == 1


def test_scorer_caches_and_counts_calls(data):
    _, dev, _, pool = data
    scorer = Scorer(SimLLM(), pool)
    first = scorer(Config(), dev[:10])
    assert scorer.calls == 10 and scorer(Config(), dev[:10]) == first and scorer.calls == 10


def test_greedy_search_finds_the_parts_that_matter(data):
    _, dev, test, pool = data
    scorer = Scorer(SimLLM(), pool)
    config = greedy_search(scorer, dev)
    assert {"definitions", "urgency_rule", "null_rule"} <= config.parts and config.only_json
    assert scorer(config, test) > scorer(Config(), test) + 0.4


def test_random_search_returns_its_best_trial(data):
    train, dev, _, pool = data
    scorer = Scorer(SimLLM(), pool)
    best = random_search(scorer, dev, train, trials=6)
    assert scorer.calls <= 6 * len(dev) and scorer(best, dev) >= scorer(Config(), dev)


def test_example_selection_only_adds_examples_that_help_on_dev(data):
    train, dev, _, pool = data
    scorer = Scorer(SimLLM(), pool)
    base = greedy_search(scorer, dev)
    chosen = select_examples(scorer, dev, train, base, k=3, candidates=6)
    assert len(chosen.examples) <= 3 and chosen.parts == base.parts
    assert scorer(chosen, dev) >= scorer(base, dev)


def test_a_tiny_dev_set_overfits(data):
    _, dev, test, pool = data
    scorer = Scorer(SimLLM(), pool)
    config = greedy_search(scorer, dev[:8])
    assert scorer(config, dev[:8]) - scorer(config, test) > 0.1
