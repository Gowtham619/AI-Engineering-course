import pytest

from version_spec import parse_requirement, parse_version, resolve, satisfies


def test_versions_compare_numerically_not_as_text():
    assert parse_version("2.10.1") == (2, 10, 1)
    assert parse_version("2.10.0") > parse_version("2.9.0")
    assert "2.10.0" < "2.9.0"  # the string comparison gets it wrong


@pytest.mark.parametrize("version, specifier, expected", [
    ("2.8.0", ">=2,<3", True),
    ("3.0.0", ">=2,<3", False),
    ("1.9.9", ">=2,<3", False),
    ("2.0", "==2.0.0", True),        # 2.0 and 2.0.0 are the same version
    ("2.4.1", "!=2.4.1", False),
    ("2.9.0", "~=2.4", True),        # compatible release: >=2.4, <3
    ("3.0.0", "~=2.4", False),
    ("2.4.9", "~=2.4.1", True),      # >=2.4.1, <2.5
    ("2.5.0", "~=2.4.1", False),
    ("5.0.0", "", True),             # no constraint: anything goes
    ("2.1", ">2.1", False),
    ("2.1", "<=2.1", True),
])
def test_satisfies(version, specifier, expected):
    assert satisfies(version, specifier) is expected


def test_parse_requirement():
    assert parse_requirement("anthropic>=2,<3") == ("anthropic", ">=2,<3")
    assert parse_requirement("numpy") == ("numpy", "")
    assert parse_requirement("pydantic-settings ~= 2.1") == ("pydantic-settings", "~= 2.1")


def test_resolve_picks_newest_matching_version():
    available = ["1.9.0", "2.0.0", "2.9.0", "2.10.0", "3.0.0"]
    assert resolve("pkg>=2,<3", available) == "2.10.0"
    assert resolve("pkg", available) == "3.0.0"
    assert resolve("pkg>=4", available) is None


@pytest.mark.parametrize("bad", ["=>2", "~=2", ">=two"])
def test_bad_constraints_are_rejected(bad):
    with pytest.raises(ValueError):
        satisfies("2.0", bad)
