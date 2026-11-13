from pathlib import Path

import pytest
from mypy import api as mypy_api

from type_hints import Err, Ok, Stack, describe, first, map_list, safe_divide, shout, to_role, total_tokens

HERE = Path(__file__).parent


def test_to_role():
    assert to_role("user") == "user"
    with pytest.raises(ValueError):
        to_role("system")


def test_total_tokens_accepts_any_counting_function():
    messages = [{"role": "user", "content": "hello there"},
                {"role": "assistant", "content": "hi"}]
    assert total_tokens(messages, count=lambda text: len(text.split())) == 3
    assert total_tokens(messages, count=len) == 13


def test_first_and_shout_handle_missing_values():
    assert first([3, 4]) == 3
    assert first([]) is None and first([], default=0) == 0
    assert shout(None) == "" and shout("hi") == "HI"


def test_generics():
    assert map_list(["a", "bb"], len) == [1, 2]
    stack: Stack[int] = Stack()
    stack.push(1), stack.push(2)
    assert stack.pop() == 2 and len(stack) == 1


def test_result_type():
    assert safe_divide(6, 3) == Ok(2.0)
    assert describe(safe_divide(1, 4)) == "result: 0.25"
    assert describe(safe_divide(1, 0)) == "failed: division by zero"
    assert isinstance(safe_divide(1, 0), Err)


def run_mypy(filename: str) -> tuple[str, int]:
    stdout, _, status = mypy_api.run(
        [str(HERE / filename), "--strict", "--no-incremental", "--no-error-summary"])
    return stdout, status


def test_lesson_code_passes_strict_type_checking():
    stdout, status = run_mypy("type_hints.py")
    assert status == 0, stdout


def test_type_checker_finds_all_five_bugs_without_running_them():
    stdout, status = run_mypy("type_errors_demo.py")
    assert status == 1
    error_lines = {line.split(":")[1] for line in stdout.splitlines() if ": error:" in line}
    assert len(error_lines) == 5, stdout
