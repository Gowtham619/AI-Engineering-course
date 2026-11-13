"""Check that your machine is ready for the course.

    uv run python tracks/00-orientation/lessons/02-environment-setup/check_env.py
"""
from __future__ import annotations

import os
import shutil
import sys

MIN_PYTHON = (3, 11)
KEY_VARS = ("ANTHROPIC_API_KEY",)


def python_ok(version: tuple[int, ...]) -> bool:
    return tuple(version[:2]) >= MIN_PYTHON


def tool_found(name: str) -> bool:
    return shutil.which(name) is not None


def api_key_set(env: dict[str, str]) -> bool:
    return any(env.get(var) for var in KEY_VARS)


def report(version: tuple[int, ...], env: dict[str, str]) -> list[tuple[str, bool, bool]]:
    """Return (label, passed, required) for each check."""
    return [
        (f"Python {version[0]}.{version[1]} (need {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+)",
         python_ok(version), True),
        ("git on PATH", tool_found("git"), True),
        ("uv on PATH", tool_found("uv"), True),
        ("model API key set (optional: the mock works without one)", api_key_set(env), False),
    ]


def main() -> int:
    checks = report(tuple(sys.version_info), dict(os.environ))
    for label, passed, required in checks:
        mark = "ok  " if passed else ("FAIL" if required else "skip")
        print(f"[{mark}] {label}")
    return 0 if all(passed for _, passed, required in checks if required) else 1


if __name__ == "__main__":
    sys.exit(main())
