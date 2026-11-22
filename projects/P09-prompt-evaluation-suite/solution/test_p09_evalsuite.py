from pathlib import Path

import pytest

from aicourse.simllm import SimLLM
from p09_evalsuite import (HERE, CachedLLM, Case, build_golden_set, calibrate, cohens_kappa, gate, load_golden,
                           load_run, main, mcnemar, parse, run_prompt, save_golden, save_run, simulated_judge)

PROMPTS = HERE / "prompts"


def fresh_llm() -> CachedLLM:
    return CachedLLM(SimLLM(), None, [SimLLM(seed) for seed in (1, 2, 3, 4)])


@pytest.fixture(scope="module")
def golden():
    return load_golden(HERE / "golden.jsonl")


@pytest.fixture(scope="module")
def runs(golden):
    return {name: run_prompt((PROMPTS / f"ticket_{name}.txt").read_text(), golden, fresh_llm())
            for name in ("v1", "v2_cleanup", "v3_reworded")}


def test_committed_golden_set_matches_the_generator(golden, tmp_path):
    assert golden == build_golden_set() and len(golden) == 240
    save_golden(golden[:5], tmp_path / "g.jsonl")
    assert load_golden(tmp_path / "g.jsonl") == golden[:5]
    assert sum(c.must_pass for c in golden) == 20


def test_parse_enforces_the_contract():
    good = '{"category": "billing", "urgency": "low", "order_id": "A1234"}'
    assert parse(good)["order_id"] == "A1234"
    for bad in (good.replace("A1234", "1234"), good.replace("billing", "Billing"), '{"category": "billing"}', "x"):
        assert parse(bad) is None


def test_cache_avoids_repeat_calls_and_keys_repeats(tmp_path):
    llm = CachedLLM(SimLLM(), tmp_path / "cache.json", [SimLLM(1)])
    first = llm.reply("Classify into billing.", "hello")
    assert llm.reply("Classify into billing.", "hello") == first and llm.calls == 1
    llm.reply("Classify into billing.", "hello", repeat=1)
    assert llm.calls == 2
    llm.save()
    again = CachedLLM(SimLLM(), tmp_path / "cache.json")
    assert again.reply("Classify into billing.", "hello") == first and again.calls == 0


def test_runs_round_trip_and_record_repeat_rates(runs, golden, tmp_path):
    save_run(runs["v1"], tmp_path / "r.json")
    loaded = load_run(tmp_path / "r.json")
    assert loaded.scores == runs["v1"].scores and loaded.must_pass_rate == runs["v1"].must_pass_rate
    assert set(runs["v1"].must_pass_rate) == {c.id for c in golden if c.must_pass}
    assert all(r in (0, 0.2, 0.4, 0.6, 0.8, 1.0) for r in runs["v1"].must_pass_rate.values())


def test_gate_decisions(runs, golden):
    assert gate(runs["v1"], runs["v1"], golden).passed
    harmful = gate(runs["v1"], runs["v2_cleanup"], golden)
    assert not harmful.passed and any("[no_order_id] order_id" in f for f in harmful.failures)
    assert gate(runs["v1"], runs["v3_reworded"], golden).passed          # a harmless rewording must not block


def test_holm_correction_keeps_noise_out_of_the_failures(runs, golden):
    result = gate(runs["v1"], runs["v3_reworded"], golden)
    assert any("[high_urgency] urgency" in n for n in result.notes)       # p = 0.004 alone, not after correction
    assert not any("[high_urgency]" in f for f in result.failures)


def test_cost_rule(runs, golden):
    pricey = load_run_copy(runs["v1"])
    pricey.tokens = runs["v1"].tokens * 2
    result = gate(runs["v1"], pricey, golden)
    assert not result.passed and "without a quality gain" in result.failures[-1]


def load_run_copy(run):
    from dataclasses import replace
    return replace(run)


def test_judge_calibration():
    assert cohens_kappa([True, False] * 10, [True, False] * 10) == 1.0
    truth = [True] * 80 + [False] * 20
    good = simulated_judge(0.97, seed=1)
    bad = simulated_judge(0.7, seed=1)
    assert calibrate([good("", None, t) for t in truth], truth)[1]
    assert not calibrate([bad("", None, t) for t in truth], truth)[1]
    assert mcnemar([True] * 3, [True] * 3) == 1.0


def test_cli_exit_codes(tmp_path):
    common = ["--golden", str(HERE / "golden.jsonl")]
    assert main(["run", "--prompt", str(PROMPTS / "ticket_v2_cleanup.txt"), "--out", str(tmp_path / "v2.json"),
                 "--cache", str(tmp_path / "c.json"), *common]) == 0
    assert main(["gate", "--baseline", str(HERE / "baseline.json"), "--candidate", str(tmp_path / "v2.json"), *common]) == 1
    assert isinstance(Case("a", "b", {}, ()), Case)


def test_current_prompt_passes_against_the_committed_baseline(golden):
    """The CI contract. Edit prompts/ticket_v1.txt in a way that lowers quality and this test fails."""
    current = run_prompt((PROMPTS / "ticket_v1.txt").read_text(), golden, fresh_llm())
    result = gate(load_run(HERE / "baseline.json"), current, golden)
    assert result.passed, result.report()
    assert Path(HERE / "baseline.json").exists()
