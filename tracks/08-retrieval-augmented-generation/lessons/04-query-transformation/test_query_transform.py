import pytest

from aicourse.docset import load_docset
from aicourse.reader import SimReader
from query_transform import (K, baseline_run, build, conversations, decompose, decomposed_run, evaluate, hypothetical_answer,
                             iterative_run, next_hop, rewrite_followup)

DS = load_docset()


@pytest.fixture(scope="module")
def setup():
    return build(DS), SimReader()


def by_kind(kind):
    return [q for q in DS.questions if q.kind == kind]


def test_rewrite_followup():
    assert rewrite_followup(["what does the Nova phone cost"], "and how much does it weigh") == "how much does the Nova phone weigh"
    assert rewrite_followup(["hi"], "and how much does it weigh") == "and how much does it weigh"          # nothing to resolve
    assert rewrite_followup(["the Nova phone"], "what does the Atlas watch cost") == "what does the Atlas watch cost"
    assert len(conversations(DS)) > 50


def test_decompose_comparisons_only():
    assert decompose("which is heavier, the Nova phone or the Atlas watch") == \
        ["what is the weight of the Nova phone", "what is the weight of the Atlas watch"]
    assert decompose("what warranty does the Nova phone come with") == ["what warranty does the Nova phone come with"]


def test_next_hop_reads_the_partner_from_passages(setup):
    retriever, _ = setup
    q = by_kind("multi")[0]
    rewritten = next_hop(q.text, retriever.search(q.text, K))
    partner = q.support[1][0].replace("-", " ")
    assert rewritten is not None and partner in rewritten.lower() and "same charger" not in rewritten
    assert next_hop("what warranty does the Nova phone come with", []) is None


def test_hypothetical_answer_is_wording_not_refusal(setup):
    _, llm = setup
    for q in by_kind("single")[:10]:
        assert not hypothetical_answer(q.text, llm).startswith("I don't know")


def test_transformations_fix_their_question_types(setup):
    retriever, llm = setup
    base_c, dec = evaluate(by_kind("compare"), baseline_run, retriever, llm), evaluate(by_kind("compare"), decomposed_run, retriever, llm)
    assert dec["compare"]["recall"] == 1.0 and dec["compare"]["accuracy"] >= base_c["compare"]["accuracy"]
    base_m, it = evaluate(by_kind("multi"), baseline_run, retriever, llm), evaluate(by_kind("multi"), iterative_run, retriever, llm)
    assert base_m["multi"]["recall"] <= 0.5 and it["multi"]["recall"] > 0.9
    assert it["multi"]["accuracy"] > base_m["multi"]["accuracy"] + 0.5 and it["calls"] == 2.0


def test_followups_need_rewriting(setup):
    retriever, _ = setup
    from aicourse.rag import supports_found
    convs = conversations(DS)
    raw = sum(supports_found(q, retriever.search(f, K)) for h, f, q in convs) / len(convs)
    fixed = sum(supports_found(q, retriever.search(rewrite_followup(h, f), K)) for h, f, q in convs) / len(convs)
    assert raw < 0.3 and fixed > 0.9
