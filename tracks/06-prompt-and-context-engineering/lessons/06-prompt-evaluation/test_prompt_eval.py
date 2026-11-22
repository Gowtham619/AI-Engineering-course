import pytest

from aicourse.llm import MockLLM
from aicourse.simllm import SimLLM
from prompt_eval import (PROMPTS, Case, Run, build_golden_set, load_cases, load_run, make_judge, mcnemar, parse,
                         regression_gate, run_prompt, save_cases, save_run)


@pytest.fixture(scope="module")
def cases():
    return build_golden_set(120)


@pytest.fixture(scope="module")
def runs(cases):
    llm = SimLLM()
    return {v: run_prompt(v, s, cases, llm) for v, s in PROMPTS.items()}


def test_golden_set_is_tagged_and_round_trips(cases, tmp_path):
    assert build_golden_set(120) == cases
    assert all(c.expected["category"] in c.tags for c in cases)
    assert any(c.must_pass for c in cases) and {"ambiguous", "no_order_id"} <= {t for c in cases for t in c.tags}
    save_cases(cases, tmp_path / "golden.jsonl")
    assert load_cases(tmp_path / "golden.jsonl") == cases


def test_runs_round_trip(runs, cases, tmp_path):
    save_run(runs["v1"], tmp_path / "baseline.json")
    loaded = load_run(tmp_path / "baseline.json")
    assert loaded.scores == runs["v1"].scores and loaded.metric("all_fields", cases) == runs["v1"].metric("all_fields", cases)


def test_parse_and_metrics(cases):
    assert parse('{"category": "billing", "urgency": "low", "order_id": null}') is not None
    assert parse('{"category": "billing"}') is None and parse("text") is None
    run = Run("x", {c.id: None for c in cases}, {c.id: {"category": False, "urgency": False, "order_id": False}
                                                 for c in cases})
    assert run.metric("valid", cases) == 0 and run.metric("all_fields", cases, "ambiguous") == 0


def test_identical_runs_pass_the_gate(runs, cases):
    gate = regression_gate(runs["v1"], runs["v1"], cases)
    assert gate.passed and gate.lines[-1] == "no change beyond tolerance" and gate.report().startswith("PASS")
    assert all(not line.startswith(("REGRESSION", "must-pass")) for line in gate.lines)


def test_removing_the_null_rule_is_caught_even_though_category_accuracy_holds(runs, cases):
    v1, v2 = runs["v1"], runs["v2-shorter"]
    assert abs(v1.metric("category", cases) - v2.metric("category", cases)) < 0.04
    gate = regression_gate(v1, v2, cases)
    assert not gate.passed
    assert any("REGRESSION [no_order_id] order_id" in line for line in gate.lines)


def test_removing_the_definitions_is_caught_on_the_ambiguous_slice(runs, cases):
    gate = regression_gate(runs["v1"], runs["v3-no-definitions"], cases)
    assert not gate.passed and any("REGRESSION [ambiguous] category" in line for line in gate.lines)


def test_must_pass_failure_alone_fails_the_gate(runs, cases):
    target = next(c for c in cases if c.must_pass and all(runs["v1"].scores[c.id].values()))
    worse = Run("w", dict(runs["v1"].outputs), {k: dict(v) for k, v in runs["v1"].scores.items()})
    worse.scores[target.id] = {"category": False, "urgency": True, "order_id": True}
    gate = regression_gate(runs["v1"], worse, cases)
    assert not gate.passed and target.id in gate.lines[0] and "newly failing" in gate.lines[0]


def test_mcnemar():
    assert mcnemar([True] * 5, [True] * 5) == 1.0
    assert mcnemar([True] * 20, [False] * 20) < 1e-5


def test_judge_parses_scores_and_refuses_to_guess():
    judge = make_judge(MockLLM(["SCORE: 4", "I'd say good", "SCORE: 9"]), "Polite and correct.")
    assert judge("Where is my order?", "It ships today.") == 4
    assert judge("q", "r") is None and judge("q", "r") is None
    assert make_judge(MockLLM(fail_times=1), "r")("q", "r") is None
    assert isinstance(Case("a", "b", {}), Case)
