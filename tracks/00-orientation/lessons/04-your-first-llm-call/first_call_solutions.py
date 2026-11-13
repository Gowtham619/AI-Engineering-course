"""Solutions to the coding exercises for lesson 0.4."""
from __future__ import annotations

import time
from collections.abc import Callable

from aicourse.llm import LLM, LLMError, Message, Reply, estimate_tokens


def trim_history(messages: list[Message], max_tokens: int) -> list[Message]:
    """Exercise 1: keep the most recent messages that fit in max_tokens.

    The result always starts with a user message, because the API requires it.
    """
    kept: list[Message] = []
    used = 0
    for message in reversed(messages):
        size = estimate_tokens(message["content"])
        if used + size > max_tokens:
            break
        kept.append(message)
        used += size
    kept.reverse()
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept


def ask_with_retry(llm: LLM, question: str, attempts: int = 3, base_delay: float = 1.0,
                   sleep: Callable[[float], None] = time.sleep) -> Reply:
    """Exercise 2: retry failed calls with exponential backoff: 1s, 2s, 4s, ...

    `sleep` is a parameter so tests can run without waiting.
    """
    for attempt in range(attempts):
        try:
            return llm.complete([{"role": "user", "content": question}])
        except LLMError:
            if attempt == attempts - 1:
                raise
            sleep(base_delay * 2 ** attempt)
    raise ValueError("attempts must be at least 1")


def conversation_cost(turn_tokens: list[tuple[int, int]],
                      input_price: float, output_price: float) -> float:
    """Exercise 3: total cost of a conversation from (input, output) tokens per turn."""
    total_in = sum(i for i, _ in turn_tokens)
    total_out = sum(o for _, o in turn_tokens)
    return (total_in * input_price + total_out * output_price) / 1_000_000
