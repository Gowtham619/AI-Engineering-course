"""Lesson 1.2: closures and the decorator patterns AI frameworks are built from."""
from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable
from typing import Any


# --- Closures -------------------------------------------------------------------

def make_counter() -> Callable[[], int]:
    """Return a function that counts its own calls. `count` lives in the closure."""
    count = 0

    def counter() -> int:
        nonlocal count  # rebind the enclosing variable instead of creating a local one
        count += 1
        return count

    return counter


# --- A plain decorator ------------------------------------------------------------

def timed(fn: Callable) -> Callable:
    """Record how long the last call took in `wrapper.last_elapsed`."""

    @functools.wraps(fn)  # keep fn's name and docstring on the wrapper
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            wrapper.last_elapsed = time.perf_counter() - start

    wrapper.last_elapsed = 0.0
    return wrapper


# --- A decorator with arguments: three levels of function -------------------------

def retry(times: int = 3, exceptions: tuple[type[Exception], ...] = (Exception,),
          delay: float = 0.0, sleep: Callable[[float], None] = time.sleep) -> Callable:
    """Call the function up to `times` times, retrying on the given exceptions."""

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times:
                        raise
                    sleep(delay)

        return wrapper

    return decorator


# --- A decorator that keeps state -------------------------------------------------

def memoize(fn: Callable) -> Callable:
    """Cache results by positional arguments. (functools.cache is the real one.)"""
    cache: dict[tuple, Any] = {}

    @functools.wraps(fn)
    def wrapper(*args):
        if args not in cache:
            cache[args] = fn(*args)
        return cache[args]

    wrapper.cache = cache
    return wrapper


# --- A registering decorator: how agent frameworks collect tools -------------------

class ToolRegistry:
    """Collect functions as "tools" a model can call.

        registry = ToolRegistry()

        @registry.tool
        def add(a: int, b: int) -> int:
            "Add two integers."
            return a + b

        registry.describe()   # what you would send to the model
        registry.call("add", a=1, b=2)
    """

    def __init__(self) -> None:
        self._tools: dict[str, Callable] = {}

    def tool(self, fn: Callable) -> Callable:
        if fn.__name__ in self._tools:
            raise ValueError(f"tool {fn.__name__!r} is already registered")
        self._tools[fn.__name__] = fn
        return fn  # unchanged: registering is the whole job

    def describe(self) -> list[dict]:
        """Build a description of each tool from its name, docstring and signature."""
        descriptions = []
        for name, fn in self._tools.items():
            params = {
                p.name: getattr(p.annotation, "__name__", str(p.annotation))
                for p in inspect.signature(fn).parameters.values()
            }
            doc = inspect.getdoc(fn) or ""
            descriptions.append({"name": name, "description": doc.split("\n")[0],
                                 "parameters": params})
        return descriptions

    def call(self, name: str, **kwargs):
        if name not in self._tools:
            raise KeyError(f"unknown tool {name!r}")
        return self._tools[name](**kwargs)
