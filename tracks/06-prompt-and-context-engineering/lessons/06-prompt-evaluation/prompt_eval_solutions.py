"""Solutions for lesson 6.6.

    uv run python tracks/06-prompt-and-context-engineering/lessons/06-prompt-evaluation/prompt_eval_solutions.py
"""
from __future__ import annotations

from collections import Counter

from aicourse.llm import LLM
from aicourse.simllm import SimLLM
from prompt_eval import FIELDS, PROMPTS, Case, Run, build_golden_set, run_prompt


# 1. The noise floor -----------------------------------------------------------------------------------------------

def noise_floor(system: str, cases: list[Case], seeds=(0, 1, 2, 3, 4)) -> dict[str, float]:
    """Run the same prompt with different random seeds (for a real model: repeat runs at the deployed
    temperature) and report how much each metric moves when nothing has changed."""
    runs = [run_prompt("same", system, cases, SimLLM(seed)) for seed in seeds]
    spread = {}
    for name in ("category", "urgency", "order_id", "all_fields"):
        values = [r.metric(name, cases) for r in runs]
        spread[name] = max(values) - min(values)
    return spread


# 2. Cost belongs in the gate ---------------------------------------------------------------------------------------

def cost_per_case(system: str, cases: list[Case], llm: LLM) -> float:
    """Mean input plus output tokens per case. A prompt that doubles in length doubles a bill."""
    total = 0
    for case in cases:
        reply = llm.complete([{"role": "user", "content": f"<ticket>{case.input}</ticket>"}], system=system)
        total += reply.input_tokens + reply.output_tokens
    return total / len(cases)


# 3. Is the golden set covering what matters? -------------------------------------------------------------------------

def coverage(cases: list[Case], minimum: int = 10) -> list[str]:
    """Tags with too few cases to measure: a slice of 5 cases has an interval of about ±40 points."""
    counts = Counter(t for c in cases for t in c.tags)
    return [f"{tag}: only {n} cases" for tag, n in sorted(counts.items()) if n < minimum]


# 4. Add the failures you find ------------------------------------------------------------------------------------------

def add_failures(cases: list[Case], run: Run, limit: int = 5) -> list[Case]:
    """Promote failing cases to must-pass once they are fixed: the golden set grows from real bugs."""
    failing = [c for c in cases if not all(run.scores[c.id][f] for f in FIELDS)][:limit]
    ids = {c.id for c in failing}
    return [Case(c.id, c.input, c.expected, c.tags, True) if c.id in ids else c for c in cases]


if __name__ == "__main__":
    cases = build_golden_set()
    print("noise floor for v1 over five seeds:", {k: f"{v:.1%}" for k, v in noise_floor(PROMPTS["v1"], cases).items()})
    llm = SimLLM()
    for version, system in PROMPTS.items():
        print(f"{version}: {cost_per_case(system, cases, llm):.0f} tokens per case")
    print("coverage gaps:", coverage(build_golden_set(40)))
    promoted = add_failures(cases, run_prompt("v1", PROMPTS["v1"], cases, llm))
    print(f"must-pass cases: {sum(c.must_pass for c in cases)} -> {sum(c.must_pass for c in promoted)}")
