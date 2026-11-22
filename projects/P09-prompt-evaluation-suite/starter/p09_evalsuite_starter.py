"""P09 starter: an evaluation suite that gates prompt changes in CI.

Copy this file into your own repository as p09_evalsuite.py and fill in the TODOs.
The brief is in ../README.md.

    python p09_evalsuite.py run  --prompt prompts/ticket_v1.txt --out runs/v1.json
    python p09_evalsuite.py gate --baseline baseline.json --candidate runs/v2.json   # exit 1 on failure
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from aicourse.llm import LLM
from aicourse.simllm import lesson_llm  # noqa: F401  (the simulator unless AICOURSE_LLM is set)
from aicourse.tickets import generate_tickets  # noqa: F401

FIELDS = ("category", "urgency", "order_id")


@dataclass(frozen=True)
class Case:
    id: str
    input: str
    expected: dict
    tags: tuple[str, ...]
    must_pass: bool = False


def build_golden_set(n: int = 240) -> list[Case]:
    raise NotImplementedError        # TODO: tag every case; mark a few must-pass; save it as JSONL and commit it


class CachedLLM:
    """TODO: an on-disk cache keyed by (model, system prompt, input, repeat number)."""

    def __init__(self, llm: LLM, path: Path | None) -> None:
        raise NotImplementedError

    def reply(self, system: str, user: str, repeat: int = 0) -> str:
        raise NotImplementedError


def parse(text: str) -> dict | None:
    raise NotImplementedError        # TODO: exactly the three keys, valid labels, an order ID like A1234 or null


@dataclass
class Run:
    outputs: dict[str, dict | None]
    scores: dict[str, dict[str, bool]]
    tokens: float = 0.0
    must_pass_rate: dict[str, float] = field(default_factory=dict)


def run_prompt(system: str, cases: list[Case], llm: CachedLLM) -> Run:
    # TODO: score every field of every case; sample must-pass cases several times and record the pass rate.
    raise NotImplementedError


def gate(baseline: Run, candidate: Run, cases: list[Case]) -> tuple[bool, list[str]]:
    # TODO: must-pass cases reliably right before and mostly wrong now fail the gate; metric drops beyond a
    # tolerance fail it only if they survive a paired test with a correction for many comparisons;
    # a large cost increase without a quality gain fails it. Return (passed, report lines).
    raise NotImplementedError


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    raise NotImplementedError        # TODO: for calibrating the judge against human labels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run")             # TODO: --prompt, --out, --golden, --cache
    sub.add_parser("gate")            # TODO: --baseline, --candidate; return 1 on failure
    args = parser.parse_args(argv)
    raise NotImplementedError(args.command)


if __name__ == "__main__":
    sys.exit(main())
