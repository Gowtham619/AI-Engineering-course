"""Lesson 1.6: what a dependency constraint such as "anthropic>=2,<3" means.

A simplified implementation for plain numeric versions. Real tools use the
`packaging` library, which also handles pre-releases, epochs and local versions.
"""
from __future__ import annotations

import re

Version = tuple[int, ...]

_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$")
_CLAUSE = re.compile(r"^(~=|==|!=|>=|<=|>|<)\s*(\d+(?:\.\d+)*)$")


def parse_version(text: str) -> Version:
    """ "2.10.1" -> (2, 10, 1). Tuples compare the way versions should."""
    try:
        return tuple(int(part) for part in text.strip().split("."))
    except ValueError:
        raise ValueError(f"not a numeric version: {text!r}") from None


def _pad(a: Version, b: Version) -> tuple[Version, Version]:
    """Make 2 and 2.0.0 comparable by padding the shorter one with zeros."""
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)), b + (0,) * (width - len(b))


def _clause_holds(version: Version, operator: str, target: Version) -> bool:
    if operator == "~=":
        # Compatible release: ~=2.4 means >=2.4 and <3; ~=2.4.1 means >=2.4.1 and <2.5.
        if len(target) < 2:
            raise ValueError("~= needs at least two version parts")
        upper = target[:-2] + (target[-2] + 1,)
        return _clause_holds(version, ">=", target) and _clause_holds(version, "<", upper)
    v, t = _pad(version, target)
    return {"==": v == t, "!=": v != t, ">=": v >= t, "<=": v <= t, ">": v > t, "<": v < t}[operator]


def satisfies(version: str, specifier: str) -> bool:
    """Does `version` meet every comma-separated clause of `specifier`?

        satisfies("2.8.0", ">=2,<3")  -> True
    """
    parsed = parse_version(version)
    for clause in filter(None, (c.strip() for c in specifier.split(","))):
        match = _CLAUSE.match(clause)
        if not match:
            raise ValueError(f"cannot parse constraint {clause!r}")
        if not _clause_holds(parsed, match.group(1), parse_version(match.group(2))):
            return False
    return True


def parse_requirement(text: str) -> tuple[str, str]:
    """ "anthropic>=2,<3" -> ("anthropic", ">=2,<3")."""
    match = _REQUIREMENT.match(text)
    if not match:
        raise ValueError(f"cannot parse requirement {text!r}")
    return match.group(1), match.group(2).strip()


def resolve(requirement: str, available: list[str]) -> str | None:
    """Pick the newest available version that satisfies the requirement.

    This is the heart of what an installer does for one package. A real
    resolver must also satisfy every package's constraints at the same time.
    """
    _, specifier = parse_requirement(requirement)
    matching = [v for v in available if satisfies(v, specifier)]
    return max(matching, key=parse_version, default=None)
