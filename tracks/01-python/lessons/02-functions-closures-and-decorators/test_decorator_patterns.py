import pytest

from decorator_patterns import ToolRegistry, make_counter, memoize, retry, timed


def test_closures_keep_independent_state():
    a, b = make_counter(), make_counter()
    assert [a(), a(), a()] == [1, 2, 3]
    assert b() == 1


def test_timed_preserves_metadata_and_records_time():
    @timed
    def work(x):
        """Double x."""
        return x * 2

    assert work(4) == 8
    assert work.__name__ == "work" and work.__doc__ == "Double x."
    assert work.last_elapsed >= 0


def test_retry_until_success():
    calls, delays = [], []

    @retry(times=3, exceptions=(ConnectionError,), delay=0.5, sleep=delays.append)
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError
        return "ok"

    assert flaky() == "ok"
    assert len(calls) == 3 and delays == [0.5, 0.5]


def test_retry_gives_up_and_ignores_other_exceptions():
    @retry(times=2, exceptions=(ConnectionError,), sleep=lambda s: None)
    def always_fails():
        raise ConnectionError

    with pytest.raises(ConnectionError):
        always_fails()

    calls = []

    @retry(times=5, exceptions=(ConnectionError,))
    def wrong_error():
        calls.append(1)
        raise ValueError

    with pytest.raises(ValueError):
        wrong_error()
    assert len(calls) == 1  # not retried


def test_memoize_calls_function_once_per_argument():
    calls = []

    @memoize
    def square(n):
        calls.append(n)
        return n * n

    assert [square(3), square(3), square(4)] == [9, 9, 16]
    assert calls == [3, 4]


def test_tool_registry_describes_and_calls():
    registry = ToolRegistry()

    @registry.tool
    def add(a: int, b: int) -> int:
        """Add two integers.

        More detail that the model does not need.
        """
        return a + b

    assert add(1, 2) == 3  # still an ordinary function
    assert registry.describe() == [{
        "name": "add", "description": "Add two integers.",
        "parameters": {"a": "int", "b": "int"}}]
    assert registry.call("add", a=2, b=5) == 7
    with pytest.raises(KeyError):
        registry.call("missing")
    with pytest.raises(ValueError):
        registry.tool(add)
