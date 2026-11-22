from aicourse.simllm import SimLLM
from prompt_eval import PROMPTS, build_golden_set, run_prompt
from prompt_eval_solutions import add_failures, cost_per_case, coverage, noise_floor


def test_noise_floor_is_small_but_not_zero():
    spread = noise_floor(PROMPTS["v1"], build_golden_set(80), seeds=(0, 1, 2))
    assert 0 < max(spread.values()) < 0.12


def test_cost_coverage_and_promotion():
    cases = build_golden_set(60)
    llm = SimLLM()
    assert cost_per_case(PROMPTS["v2-shorter"], cases, llm) < cost_per_case(PROMPTS["v1"], cases, llm)
    assert coverage(build_golden_set(20), minimum=10) and coverage(cases, minimum=1) == []
    promoted = add_failures(cases, run_prompt("v1", PROMPTS["v1"], cases, llm), limit=3)
    assert sum(c.must_pass for c in promoted) - sum(c.must_pass for c in cases) <= 3
