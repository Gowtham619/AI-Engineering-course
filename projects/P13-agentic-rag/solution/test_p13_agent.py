import json

import pytest

from aicourse.docset import load_docset
from p13_agent import AgenticQA, Tools, compare, extra_questions, sign_test
from p12_docqa import DocQA

DS = load_docset()


@pytest.fixture(scope="module")
def agent():
    return AgenticQA(DocQA(DS, k=5, alpha=0.3))


def test_table_is_extracted_from_documents_and_matches_the_facts():
    tools = Tools(DocQA(DS))
    for g in DS.guides.values():
        row = tools.table[g.product]
        assert row["weight"] == g.facts["weight"] and row["price"] == g.facts["price"] and row["water"] == g.facts["water"]


def test_multi_hop_takes_two_searches(agent):
    q = next(q for q in DS.questions if q.kind == "multi")
    r = agent.ask(q.text)
    assert r["tool calls"] == 2 and q.answer in r["text"] and r["grounded"]


def test_typos_and_aggregates(agent):
    extra = extra_questions(DS)
    typo = next(q for q in extra if q.kind == "typo")
    r = agent.ask(typo.text)
    assert r["tool calls"] == 3 and typo.answer in r["text"]
    agg = next(q for q in extra if q.kind == "aggregate")
    assert agent.ask(agg.text)["text"] == agg.answer


def test_unsupported_answers_are_refused(agent):
    assert agent.ask("what colours is the Atlas tablet available in")["text"].startswith("I don't know")


def test_sign_test():
    assert sign_test([False] * 8, [True] * 8) < 0.01 and sign_test([True] * 5, [True] * 5) == 1.0


def test_beats_p12_on_multi_hop_without_losing_elsewhere():
    r = compare(DS)["by kind"]
    assert r["multi"]["P13"] > r["multi"]["P12"] and r["multi"]["p"] < 0.05
    for kind in ("single", "unanswerable"):
        assert r[kind]["P13"] >= r[kind]["P12"]
