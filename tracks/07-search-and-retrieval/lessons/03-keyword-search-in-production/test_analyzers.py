import json
import random

import pytest

from aicourse.searchdata import load_benchmark
from analyzers import (CONFIGS, OPENSEARCH_INDEX, OPENSEARCH_QUERY, POSTGRES, FuzzyQuery, WithNgramField, add_synonyms,
                       add_typo, char_ngrams, edit_distance, evaluate_config, evaluate_run, keep_codes, make_analyzer,
                       stem, tokens, without_stopwords)


def test_building_blocks():
    assert tokens("Lumen LU-7064, battery!") == ["lumen", "lu", "7064", "battery"]
    assert without_stopwords(["what", "is", "the", "battery"]) == ["battery"]
    assert keep_codes("the LU-7064 and AB-1234") == ["lu-7064", "ab-1234"]
    assert char_ngrams(["lumen"]) == ["~#lu", "~lum", "~ume", "~men", "~en#"]


@pytest.mark.parametrize("word, expected", [("costs", "cost"), ("connecting", "connect"), ("connected", "connect"),
                                            ("batteries", "battery"), ("running", "run"), ("cats", "cat"),
                                            ("bus", "bus"), ("7064", "7064"), ("glass", "glass")])
def test_stem(word, expected):
    assert stem(word) == expected


def test_synonyms_map_every_phrasing_to_one_term():
    for text in ("battery life", "charge duration", "runtime on a charge"):
        terms = make_analyzer(stopwords=True, stemming=True, synonyms=True)(text)
        assert "topic_battery" in terms
    assert add_synonyms(["hello"]) == ["hello"]


def test_edit_distance():
    assert edit_distance("vela", "vela") == 0 and edit_distance("vela", "vlea") == 1    # a swap is one edit
    assert edit_distance("lumen", "lumens") == 1 and edit_distance("kitten", "sitting") == 3


def test_typos_and_correction():
    rng = random.Random(0)
    typo = add_typo("what is the battery life of the Vela router", rng)
    assert typo != "what is the battery life of the Vela router" and len(typo) == len("what is the battery life of the Vela router")
    bench = load_benchmark()
    fuzzy = FuzzyQuery(bench.docs, make_analyzer(**CONFIGS["+ synonyms"]))
    assert fuzzy.correct("battery life of the Vlea router") == "battery life of the vela router"
    assert fuzzy.correct("the zzzzzzzz") == "the zzzzzzzz"                               # nothing close: unchanged


@pytest.fixture(scope="module")
def bench():
    return load_benchmark()


def test_ablation_shape(bench):
    dev = bench.queries["dev"]
    plain = evaluate_config(bench, dev, make_analyzer())
    full = evaluate_config(bench, dev, make_analyzer(**CONFIGS["+ synonyms"]))
    codes = evaluate_config(bench, dev, make_analyzer(**CONFIGS["+ whole codes"]))
    assert full["paraphrase"] > plain["paraphrase"] + 0.05 and full["all"] > plain["all"] + 0.05
    assert codes["code"] > plain["code"] + 0.03


def test_typo_handling(bench):
    dev = [(q, t) for q, t in bench.queries["dev"] if bench.query_types[q] != "code"][:120]
    rng = random.Random(0)
    typos = [(q, add_typo(t, rng)) for q, t in dev]
    best = make_analyzer(**CONFIGS["+ synonyms"])
    plain = evaluate_run(bench, typos, FuzzyQuery(bench.docs, best).index.run(typos))["all"]
    fuzzy = evaluate_run(bench, typos, FuzzyQuery(bench.docs, best).run(typos))["all"]
    grams = evaluate_run(bench, typos, WithNgramField(bench.docs, best).run(typos))["all"]
    assert fuzzy > grams > plain


def test_production_configs_are_well_formed():
    assert json.loads(json.dumps(OPENSEARCH_INDEX))["mappings"]["properties"]["code"]["type"] == "keyword"
    assert OPENSEARCH_QUERY["query"]["multi_match"]["fields"] == ["title^2", "body"]
    assert "GIN" in POSTGRES and "websearch_to_tsquery" in POSTGRES
