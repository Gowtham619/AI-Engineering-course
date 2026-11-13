"""Solutions to the coding exercises for lesson 1.2."""
from __future__ import annotations

import functools
import inspect
import time
from collections import deque
from collections.abc import Callable


def count_calls(fn: Callable) -> Callable:
    """Exercise 1: expose the number of calls as `wrapper.calls`."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return fn(*args, **kwargs)

    wrapper.calls = 0
    return wrapper


class RateLimitExceeded(Exception):
    pass


def rate_limit(max_calls: int, period: float,
               clock: Callable[[], float] = time.monotonic) -> Callable:
    """Exercise 2: allow at most max_calls calls in any window of `period` seconds."""

    def decorator(fn: Callable) -> Callable:
        recent: deque[float] = deque()  # times of calls inside the current window

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            now = clock()
            while recent and now - recent[0] >= period:
                recent.popleft()
            if len(recent) >= max_calls:
                raise RateLimitExceeded(f"more than {max_calls} calls in {period}s")
            recent.append(now)
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def validate_types(fn: Callable) -> Callable:
    """Exercise 3: check arguments against simple class annotations at call time."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        for name, value in bound.arguments.items():
            expected = signature.parameters[name].annotation
            if isinstance(expected, type) and not isinstance(value, expected):
                raise TypeError(
                    f"{name} must be {expected.__name__}, got {type(value).__name__}")
        return fn(*args, **kwargs)

    return wrapper
