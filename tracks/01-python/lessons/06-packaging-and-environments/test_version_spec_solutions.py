import pytest

from version_spec_solutions import bump, check_lock, conflict


def test_bump():
    assert bump("1.4.2", "patch") == "1.4.3"
    assert bump("1.4.2", "minor") == "1.5.0"
    assert bump("1.4.2", "major") == "2.0.0"
    assert bump("2", "minor") == "2.1.0"
    with pytest.raises(ValueError):
        bump("1.0.0", "build")


def test_check_lock():
    locked = {"anthropic": "2.8.0", "numpy": "1.26.4"}
    assert check_lock(["anthropic>=2,<3"], locked) == []
    assert check_lock(["numpy>=2", "pandas"], locked) == [
        "numpy: locked 1.26.4 does not satisfy >=2", "pandas: not in lock file"]


def test_conflict():
    available = ["1.0.0", "1.5.0", "2.0.0", "2.5.0"]
    assert conflict(">=2", "<2", available)
    assert not conflict(">=1.5", "<2.5", available)
