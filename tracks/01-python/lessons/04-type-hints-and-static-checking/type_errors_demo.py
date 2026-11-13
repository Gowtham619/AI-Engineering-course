"""Five bugs that run without any error until the bad line executes, or never fail
at all and just give wrong results. A type checker finds all five without running
anything:

    uv run mypy tracks/01-python/lessons/04-type-hints-and-static-checking/type_errors_demo.py
"""
from __future__ import annotations

from type_hints import Message, Stack, first, shout


def bug_1_wrong_literal() -> Message:
    return {"role": "system", "content": "hi"}  # "system" is not a Role


def bug_2_missing_key() -> Message:
    return {"role": "user"}  # no "content"


def bug_3_unchecked_optional(names: list[str]) -> str:
    return first(names).upper()  # first() can return None


def bug_4_wrong_argument_type() -> str:
    return shout(42)  # an int is not str | None


def bug_5_mixed_container() -> None:
    stack: Stack[int] = Stack()
    stack.push("three")  # a str pushed onto a stack of ints
