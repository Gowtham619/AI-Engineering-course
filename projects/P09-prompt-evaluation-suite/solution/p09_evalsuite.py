"""P09 reference solution: an evaluation suite that gates prompt changes in CI.

    python p09_evalsuite.py run  --prompt prompts/ticket_v1.txt --out runs/v1.json
    python p09_evalsuite.py gate --baseline baseline.json --candidate runs/v2.json      # exit code 1 on failure
    python p09_evalsuite.py calibrate-judge

Everything runs offline against the course simulator unless AICOURSE_LLM names
a real provider. Responses are cached on disk by (model, prompt, input), so a
CI run on an unchanged prompt makes no model calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from aicourse.llm import LLM, LLMError
from aicourse.simllm import lesson_llm
from aicourse.tickets import CATEGORIES, generate_tickets

HERE = Path(__file__).parent
FIELDS = ("category", "urgency", "order_id")
METRICS = ("valid", *FIELDS, "all_fields")
SLICES = ("ambiguous", "no_order_id", "high_urgency")


# --- Golden set ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    id: str
    input: str
    expected: dict
    tags: tuple[str, ...]
    must_pass: bool = False


def build_golden_set(n: int = 240, seed: int = 101) -> list[Case]:
    cases = []
    for t in generate_tickets(n, seed=seed):
        tags = (t.category, "ambiguous" if t.ambiguous else "clear",
                "no_order_id" if t.order_id is None else "has_order_id", f"{t.urgency}_urgency")
        must = int(t.id[1:]) % 12 == 0
        cases.append(Case(t.id, t.text, {"category": t.category, "urgency": t.urgency, "order_id": t.order_id},
                          tags, must))
    return cases


def save_golden(cases: list[Case], path: Path) -> None:
    path.write_text("".join(json.dumps(asdict(c)) + "\n" for c in cases))


def load_golden(path: Path) -> list[Case]:
    return [Case(r["id"], r["input"], r["expected"], tuple(r["tags"]), r["must_pass"])
            for r in map(json.loads, path.read_text().splitlines()) if r]


# --- Running a prompt, with a response cache -----------------------------------------------------------------------------

class CachedLLM:
    """Wraps an LLM with an on-disk cache keyed by model, system prompt and input."""

    def __init__(self, llm: LLM, path: Path | None, repeat_llms: list[LLM] | None = None) -> None:
        self.llm, self.path = llm, path
        self.repeat_llms = repeat_llms or []          # extra samples; a real model varies on its own, the simulator by seed
        self.cache: dict[str, str] = json.loads(path.read_text()) if path and path.exists() else {}
        self.calls = 0

    def reply(self, system: str, user: str, repeat: int = 0) -> str:
        key = hashlib.sha256(json.dumps([self.llm.model, system, user, repeat]).encode()).hexdigest()
        if key not in self.cache:
            self.calls += 1
            llm = self.llm if repeat == 0 else self.repeat_llms[(repeat - 1) % len(self.repeat_llms)]
            self.cache[key] = llm.complete([{"role": "user", "content": user}], system=system, max_tokens=300).text
        return self.cache[key]

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.cache, sort_keys=True))


def parse(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or set(data) != set(FIELDS):
        return None
    if data["category"] not in CATEGORIES or data["urgency"] not in ("high", "low"):
        return None
    if data["order_id"] is not None and not (isinstance(data["order_id"], str) and re.fullmatch(r"A\d{4}", data["order_id"])):
        return None
    return data


@dataclass
class Run:
    prompt_sha: str
    model: str
    outputs: dict[str, dict | None]
    scores: dict[str, dict[str, bool]]
    tokens: float = 0.0
    judge: dict[str, bool] = field(default_factory=dict)
    must_pass_rate: dict[str, float] = field(default_factory=dict)   # share of repeats with every field right

    def outcomes(self, metric: str, cases: list[Case]) -> list[bool]:
        if metric == "valid":
            return [self.outputs[c.id] is not None for c in cases]
        if metric == "all_fields":
            return [all(self.scores[c.id].values()) for c in cases]
        if metric == "judge":
            return [self.judge.get(c.id, False) for c in cases]
        return [self.scores[c.id][metric] for c in cases]

    def metric(self, metric: str, cases: list[Case]) -> float:
        values = self.outcomes(metric, cases)
        return sum(values) / len(values)


def run_prompt(system: str, cases: list[Case], llm: CachedLLM, repeats: int = 5) -> Run:
    outputs, tokens = {}, 0
    for c in cases:
        user = f"<ticket>{c.input}</ticket>"
        try:
            text = llm.reply(system, user)
        except LLMError:
            text = ""
        outputs[c.id] = parse(text)
        tokens += (len(system) + len(user) + len(text)) / 4
    scores = {c.id: {f: outputs[c.id] is not None and outputs[c.id][f] == c.expected[f] for f in FIELDS} for c in cases}
    rates = {}
    for c in cases:
        if c.must_pass:                       # a single sample of a non-deterministic model is not a verdict
            samples = [outputs[c.id]] + [parse(llm.reply(system, f"<ticket>{c.input}</ticket>", r))
                                         for r in range(1, repeats if llm.repeat_llms else 1)]
            rates[c.id] = sum(o == c.expected for o in samples) / len(samples)
    return Run(hashlib.sha256(system.encode()).hexdigest()[:12], llm.llm.model, outputs, scores, tokens / len(cases),
               must_pass_rate=rates)


def save_run(run: Run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(run), sort_keys=True, indent=1))


def load_run(path: Path) -> Run:
    return Run(**json.loads(path.read_text()))


# --- The judge, trusted only after calibration ---------------------------------------------------------------------------

JUDGE_PROMPT = """You check a support-ticket classification. Ticket:
{ticket}

Classification: {output}

Is the category right, and does the order_id appear in the ticket (or is it null when there is none)?
Reply with one line: "VERDICT: PASS" or "VERDICT: FAIL"."""


def llm_judge(llm: LLM) -> Callable[[str, dict | None], bool | None]:
    def judge(ticket: str, output: dict | None) -> bool | None:
        if output is None:
            return False
        try:
            text = llm.complete([{"role": "user", "content": JUDGE_PROMPT.format(ticket=ticket, output=json.dumps(output))}],
                                max_tokens=20).text
        except LLMError:
            return None
        m = re.search(r"VERDICT:\s*(PASS|FAIL)", text, re.I)
        return None if m is None else m.group(1).upper() == "PASS"
    return judge


def simulated_judge(accuracy: float, seed: int = 0) -> Callable[[str, dict | None, bool], bool]:
    """A stand-in judge that agrees with the truth `accuracy` of the time, for exercising calibration offline."""
    rng = random.Random(seed)
    return lambda ticket, output, truth: truth if rng.random() < accuracy else not truth


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def calibrate(judge_labels: list[bool], human_labels: list[bool], minimum_kappa: float = 0.6) -> tuple[float, bool]:
    kappa = cohens_kappa(judge_labels, human_labels)
    return kappa, kappa >= minimum_kappa


# --- The gate ------------------------------------------------------------------------------------------------------------------

def mcnemar(a: list[bool], b: list[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


@dataclass
class GateResult:
    passed: bool
    failures: list[str]
    notes: list[str]

    def report(self) -> str:
        lines = ["PASS" if self.passed else "FAIL"]
        lines += [f"  FAIL  {f}" for f in self.failures] + [f"  note  {n}" for n in self.notes]
        return "\n".join(lines)


def gate(baseline: Run, candidate: Run, cases: list[Case], tolerance: float = 0.02, alpha: float = 0.05,
         max_cost_increase: float = 0.25) -> GateResult:
    """Fail on must-pass cases that passed (on a majority of repeats) before and fail now, and on drops beyond
    `tolerance` that survive a Holm-Bonferroni correction across every metric and slice tested."""
    failures, notes = [], []
    rate = lambda run, c: run.must_pass_rate.get(c.id, float(all(run.scores[c.id].values())))
    for c in cases:
        if not c.must_pass:
            continue
        before, after = rate(baseline, c), rate(candidate, c)
        if before < 1.0:                  # not reliably right even before the change: cannot guard anything
            notes.append(f"must-pass case {c.id} is unstable in the baseline ({before:.0%} of samples right)")
        elif after <= 0.4:                # was right on every sample, now wrong on most
            failures.append(f"must-pass case {c.id}: right on {before:.0%} of samples before, {after:.0%} now "
                            f"(expected {c.expected})")
    slices = {"all": cases, **{s: [c for c in cases if s in c.tags] for s in SLICES}}
    metrics = METRICS + (("judge",) if baseline.judge and candidate.judge else ())
    tests = []                                          # (p, is a drop beyond tolerance, line)
    for slice_name, chosen in slices.items():
        if len(chosen) < 15:
            notes.append(f"slice {slice_name} has only {len(chosen)} cases: not gated")
            continue
        for m in metrics:
            before, after = baseline.metric(m, chosen), candidate.metric(m, chosen)
            p = mcnemar(baseline.outcomes(m, chosen), candidate.outcomes(m, chosen))
            tests.append((p, after < before - tolerance, f"[{slice_name}] {m}: {before:.1%} -> {after:.1%} (p = {p:.2g})",
                          abs(after - before) > tolerance))
    # Holm-Bonferroni: with many comparisons, some small p-values appear by chance alone.
    rejecting = True
    for rank, (p, drop, line, changed) in enumerate(sorted(tests)):
        rejecting = rejecting and p < alpha / (len(tests) - rank)
        if drop and rejecting:
            failures.append(line)
        elif changed:
            notes.append(line)
    if baseline.tokens and candidate.tokens > baseline.tokens * (1 + max_cost_increase):
        better = candidate.metric("all_fields", cases) > baseline.metric("all_fields", cases) + tolerance
        line = f"cost per case {baseline.tokens:.0f} -> {candidate.tokens:.0f} tokens"
        (notes if better else failures).append(line + ("" if better else " without a quality gain"))
    return GateResult(not failures, failures, notes)


# --- Command line ------------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prompt evaluation suite")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--prompt", type=Path, required=True)
    r.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    r.add_argument("--cache", type=Path, default=HERE / ".cache" / "responses.json")
    r.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("gate")
    g.add_argument("--baseline", type=Path, required=True)
    g.add_argument("--candidate", type=Path, required=True)
    g.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    sub.add_parser("calibrate-judge")
    args = parser.parse_args(argv)

    if args.command == "run":
        cases = load_golden(args.golden)
        llm = CachedLLM(lesson_llm(), args.cache, [lesson_llm(seed) for seed in (1, 2, 3, 4)])
        run = run_prompt(args.prompt.read_text(), cases, llm)
        llm.save()
        save_run(run, args.out)
        print(f"{args.prompt.name}: " + ", ".join(f"{m} {run.metric(m, cases):.1%}" for m in METRICS)
              + f"; {llm.calls} model calls (the rest cached)")
        return 0
    if args.command == "gate":
        result = gate(load_run(args.baseline), load_run(args.candidate), load_golden(args.golden))
        print(result.report())
        return 0 if result.passed else 1
    cases = load_golden(HERE / "golden.jsonl")[:120]
    run = run_prompt((HERE / "prompts" / "ticket_v1.txt").read_text(), cases, CachedLLM(lesson_llm(), None))
    truth = run.outcomes("all_fields", cases)
    for accuracy in (0.95, 0.85, 0.7):
        judge = simulated_judge(accuracy)
        kappa, trusted = calibrate([judge(c.input, run.outputs[c.id], t) for c, t in zip(cases, truth)], truth)
        print(f"judge agreeing {accuracy:.0%} of the time: kappa {kappa:.2f} -> {'trusted' if trusted else 'rejected'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
