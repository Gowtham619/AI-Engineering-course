"""Solutions to the coding exercises for lesson 1.6."""
from __future__ import annotations

from version_spec import parse_requirement, parse_version, satisfies


def bump(version: str, part: str) -> str:
    """Exercise 1: semantic-version bump. bump("1.4.2", "minor") -> "1.5.0"."""
    major, minor, patch = (parse_version(version) + (0, 0, 0))[:3]
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError("part must be 'major', 'minor' or 'patch'")


def check_lock(requirements: list[str], locked: dict[str, str]) -> list[str]:
    """Exercise 2: report requirements that the locked versions do not satisfy."""
    problems = []
    for requirement in requirements:
        name, specifier = parse_requirement(requirement)
        if name not in locked:
            problems.append(f"{name}: not in lock file")
        elif not satisfies(locked[name], specifier):
            problems.append(f"{name}: locked {locked[name]} does not satisfy {specifier}")
    return problems


def conflict(spec_a: str, spec_b: str, available: list[str]) -> bool:
    """Exercise 3: True if no available version satisfies both constraints."""
    return not any(satisfies(v, spec_a) and satisfies(v, spec_b) for v in available)
