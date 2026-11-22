"""Lesson 6.6: a golden set, per-field scoring, and a regression gate for prompt changes.

    uv run python tracks/06-prompt-and-context-engineering/lessons/06-prompt-evaluation/prompt_eval.py

The model is the course simulator unless AICOURSE_LLM names a real provider
(see src/aicourse/simllm.py for the rules behind its numbers).
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from aicourse.llm import LLM, LLMError
from aicourse.simllm import lesson_llm
from aicourse.tickets import CATEGORIES, DEFINITIONS, generate_tickets

FIELDS = ("category", "urgency", "order_id")


# --- The golden set ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    id: str
    input: str
    expected: dict
    tags: tuple[str, ...] = ()
    must_pass: bool = False          # a case that must never fail, whatever the averages say


def build_golden_set(n: int = 200, seed: int = 11) -> list[Case]:
    """Cases from labelled tickets, tagged so that results can be sliced. Every ambiguous ticket and every
    ticket without an order number is tagged; a few of each are marked must-pass."""
    cases = []
    for t in generate_tickets(n, seed=seed):
        tags = [t.category, "ambiguous" if t.ambiguous else "clear", "no_order_id" if t.order_id is None else "order_id"]
        must = (t.order_id is None and int(t.id[1:]) % 10 == 0) or (t.ambiguous and int(t.id[1:]) % 10 == 1)
        cases.append(Case(t.id, t.text, {"category": t.category, "urgency": t.urgency, "order_id": t.order_id},
                          tuple(tags), must))
    return cases


def save_cases(cases: list[Case], path: Path) -> None:
    path.write_text("\n".join(json.dumps(asdict(c)) for c in cases) + "\n")


def load_cases(path: Path) -> list[Case]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [Case(r["id"], r["input"], r["expected"], tuple(r["tags"]), r["must_pass"]) for r in rows]


# --- Running a prompt ------------------------------------------------------------------------------------------

def parse(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) and set(data) == set(FIELDS) else None


@dataclass
class Run:
    prompt_version: str
    outputs: dict[str, dict | None]                       # case id -> parsed output, None if unusable
    scores: dict[str, dict[str, bool]] = field(default_factory=dict)    # case id -> field -> correct

    def metric(self, name: str, cases: list[Case], tag: str | None = None) -> float:
        chosen = [c for c in cases if tag is None or tag in c.tags]
        if name == "valid":
            return sum(self.outputs[c.id] is not None for c in chosen) / len(chosen)
        if name == "all_fields":
            return sum(all(self.scores[c.id].values()) for c in chosen) / len(chosen)
        return sum(self.scores[c.id][name] for c in chosen) / len(chosen)


def run_prompt(version: str, system: str, cases: list[Case], llm: LLM) -> Run:
    outputs = {}
    for case in cases:
        try:
            outputs[case.id] = parse(llm.complete([{"role": "user", "content": f"<ticket>{case.input}</ticket>"}],
                                                  system=system, max_tokens=200).text)
        except LLMError:
            outputs[case.id] = None
    scores = {c.id: {f: outputs[c.id] is not None and outputs[c.id][f] == c.expected[f] for f in FIELDS}
              for c in cases}
    return Run(version, outputs, scores)


def save_run(run: Run, path: Path) -> None:
    path.write_text(json.dumps({"prompt_version": run.prompt_version, "outputs": run.outputs, "scores": run.scores}))


def load_run(path: Path) -> Run:
    data = json.loads(path.read_text())
    return Run(data["prompt_version"], data["outputs"], data["scores"])


# --- The regression gate ----------------------------------------------------------------------------------------

def mcnemar(a: list[bool], b: list[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


@dataclass
class Gate:
    passed: bool
    lines: list[str]

    def report(self) -> str:
        return ("PASS" if self.passed else "FAIL") + "\n" + "\n".join(self.lines)


METRICS = ("valid", "category", "urgency", "order_id", "all_fields")
SLICES = ("ambiguous", "no_order_id")


def regression_gate(baseline: Run, candidate: Run, cases: list[Case], tolerance: float = 0.02,
                    alpha: float = 0.05) -> Gate:
    """Fail if a must-pass case that passed before now fails, or if any metric, overall or on a slice,
    drops by more than `tolerance` with a paired test showing the drop is unlikely to be noise.
    Must-pass cases that already failed in the baseline are reported, not blocking: they are known bugs."""
    lines, passed = [], True
    ok = lambda run, c: all(run.scores[c.id].values())
    broken = [c.id for c in cases if c.must_pass and ok(baseline, c) and not ok(candidate, c)]
    known = [c.id for c in cases if c.must_pass and not ok(baseline, c) and not ok(candidate, c)]
    if broken:
        passed = False
        lines.append(f"must-pass cases newly failing: {', '.join(broken)}")
    if known:
        lines.append(f"known failures (failing before and after): {', '.join(known)}")
    for tag in (None, *SLICES):
        chosen = [c for c in cases if tag is None or tag in c.tags]
        for name in METRICS:
            before, after = baseline.metric(name, cases, tag), candidate.metric(name, cases, tag)
            if name == "valid":
                pa = [baseline.outputs[c.id] is not None for c in chosen]
                pb = [candidate.outputs[c.id] is not None for c in chosen]
            elif name == "all_fields":
                pa = [all(baseline.scores[c.id].values()) for c in chosen]
                pb = [all(candidate.scores[c.id].values()) for c in chosen]
            else:
                pa = [baseline.scores[c.id][name] for c in chosen]
                pb = [candidate.scores[c.id][name] for c in chosen]
            p = mcnemar(pa, pb)
            worse = after < before - tolerance and p < alpha
            if worse:
                passed = False
            if worse or abs(after - before) > tolerance:
                where = f"[{tag}]" if tag else "[all]"
                lines.append(f"{'REGRESSION' if worse else 'change'} {where} {name}: {before:.1%} -> {after:.1%} "
                             f"(p = {p:.2g})")
    if not any(line.startswith(("REGRESSION", "change", "must-pass")) for line in lines):
        lines.append("no change beyond tolerance")
    return Gate(passed, lines)


# --- A model as judge, for outputs a rule cannot check -----------------------------------------------------------------

JUDGE = """Grade this reply to a customer against the rubric. Reply with one line: "SCORE: <1-5>".

Rubric: {rubric}

Customer message: {message}
Reply: {reply}"""


def make_judge(llm: LLM, rubric: str) -> Callable[[str, str], int | None]:
    """A 1-5 judge. Returns None when the reply cannot be parsed: a missing score is never counted as a pass.
    Calibrate it against human labels before trusting it (lesson 5.12)."""
    def judge(message: str, reply: str) -> int | None:
        try:
            text = llm.complete([{"role": "user", "content": JUDGE.format(rubric=rubric, message=message,
                                                                          reply=reply)}], max_tokens=20).text
        except LLMError:
            return None
        match = re.search(r"SCORE:\s*([1-5])\b", text)
        return int(match.group(1)) if match else None
    return judge


# --- Three versions of the prompt ---------------------------------------------------------------------------------------

DEFS = "Definitions:\n" + "\n".join(f"- {k}: {v}" for k, v in DEFINITIONS.items())
URGENCY = "Urgency: high if the customer asks for it to be fixed today, immediately, urgently or asap; otherwise low."
NULLS = 'If the ticket has no order number, set "order_id" to null. Never invent one.'
OUTPUT = ('Respond with only a JSON object with the keys "category", "urgency" and "order_id", and no other text.')
TASK = "Classify the support ticket inside <ticket> tags into one of: " + ", ".join(CATEGORIES) + "."

PROMPTS = {
    "v1": "\n\n".join([TASK, DEFS, URGENCY, NULLS, OUTPUT]),
    # A well-meant tidy-up: shorter, "the model knows what null means"; the null rule went with it.
    "v2-shorter": "\n\n".join([TASK, DEFS, URGENCY, OUTPUT]),
    # Someone else's change: the definitions were "too long", so they were cut to the names.
    "v3-no-definitions": "\n\n".join([TASK, URGENCY, NULLS, OUTPUT]),
}


if __name__ == "__main__":
    llm = lesson_llm()
    cases = build_golden_set()
    print(f"golden set: {len(cases)} cases, {sum(c.must_pass for c in cases)} must-pass, "
          f"{sum('ambiguous' in c.tags for c in cases)} ambiguous, {sum('no_order_id' in c.tags for c in cases)} "
          f"without an order number. Model: {llm.model}\n")
    runs = {v: run_prompt(v, system, cases, llm) for v, system in PROMPTS.items()}
    print(f"{'version':20} " + " ".join(f"{m:>10}" for m in METRICS))
    for v, r in runs.items():
        print(f"{v:20} " + " ".join(f"{r.metric(m, cases):>10.1%}" for m in METRICS))

    for candidate in ("v2-shorter", "v3-no-definitions"):
        print(f"\ngate: v1 -> {candidate}\n{regression_gate(runs['v1'], runs[candidate], cases).report()}")
