"""Solutions for lesson 6.2.

    uv run python tracks/06-prompt-and-context-engineering/lessons/02-core-prompt-patterns/prompt_patterns_solutions.py
"""
from __future__ import annotations

import difflib
import math
import random
from dataclasses import replace

from aicourse.llm import LLM
from aicourse.simllm import lesson_llm
from aicourse.tickets import DEFINITIONS, Ticket, generate_tickets
from prompt_patterns import NULLS, OUTPUT, TASK, URGENCY, Prompt, example_answer, parse_strict, pick_examples


# 1. Per-ticket outcomes, so two prompts can be compared case by case ------------------------------------------------

def outcomes(prompt: Prompt, tickets: list[Ticket], llm: LLM) -> list[bool]:
    results = []
    for t in tickets:
        reply = parse_strict(llm.complete([{"role": "user", "content": prompt.user(t.text)}],
                                          system=prompt.system(), max_tokens=200).text)
        results.append(reply is not None and reply["category"] == t.category)
    return results


def mcnemar(a: list[bool], b: list[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# 2. Which examples? ----------------------------------------------------------------------------------------------------

def random_examples(pool: list[Ticket], k: int, seed: int = 0) -> tuple[tuple[str, dict], ...]:
    return tuple((t.text, example_answer(t)) for t in random.Random(seed).sample(pool, k))


# 3. Review a prompt change like a code change ----------------------------------------------------------------------------

def prompt_diff(old: str, new: str) -> str:
    return "\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), "prompt v1", "prompt v2", lineterm=""))


if __name__ == "__main__":
    llm = lesson_llm()
    tickets, pool = generate_tickets(300, seed=1), generate_tickets(60, seed=2)
    base = Prompt(TASK, definitions=DEFINITIONS, rules=(URGENCY, NULLS), output=OUTPUT)
    covering = pick_examples(pool)
    with_examples = replace(base, examples=covering)
    a, b = outcomes(base, tickets, llm), outcomes(with_examples, tickets, llm)
    print(f"no examples {sum(a) / len(a):.1%}, hard-case examples {sum(b) / len(b):.1%}, McNemar p = {mcnemar(a, b):.2g}")

    for seed in range(3):
        r = outcomes(replace(base, examples=random_examples(pool, len(covering), seed)), tickets, llm)
        print(f"  {len(covering)} random examples (draw {seed}): {sum(r) / len(r):.1%}")

    print("\n" + prompt_diff(Prompt(TASK, output=OUTPUT).system(), replace(Prompt(TASK, output=OUTPUT), rules=(NULLS,)).system()))
