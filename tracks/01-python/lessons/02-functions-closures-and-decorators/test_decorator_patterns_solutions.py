import pytest

from decorator_patterns_solutions import (RateLimitExceeded, count_calls, rate_limit,
                                          validate_types)


def test_count_calls():
    @count_calls
    def ping():
        return "pong"

    ping(), ping()
    assert ping.calls == 2 and ping.__name__ == "ping"


def test_rate_limit_sliding_window():
    now = [0.0]

    @rate_limit(max_calls=2, period=10, clock=lambda: now[0])
    def call():
        return "ok"

    assert call() == "ok"
    now[0] = 5
    assert call() == "ok"
    with pytest.raises(RateLimitExceeded):
        call()
    now[0] = 10  # the first call has left the window
    assert call() == "ok"
    with pytest.raises(RateLimitExceeded):
        call()


def test_validate_types():
    @validate_types
    def repeat(text: str, times: int = 2):
        return text * times

    assert repeat("ab") == "abab"
    assert repeat("ab", times=3) == "ababab"
    with pytest.raises(TypeError, match="times must be int, got str"):
        repeat("ab", "3")
