"""Solutions to the coding exercises for lesson 1.7."""
from __future__ import annotations

from typing import Literal

from aicourse.llm import LLM

Sentiment = Literal["positive", "negative", "neutral"]


def truncate_words(text: str, limit: int) -> str:
    """Exercise 1: the fixed version. The three bugs in the original were:

    1. `<` instead of `<=`: text with exactly `limit` words got "..." appended.
    2. split(" ") counted the empty strings between repeated spaces as words,
       and did not split on newlines or tabs.
    3. No check on `limit`: 0 returned "..." and a negative limit cut from the end.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]) + "..."


def classify_sentiment(llm: LLM, text: str) -> Sentiment:
    """Exercise 2: ask for one word and refuse to return anything else."""
    reply = llm.complete(
        [{"role": "user", "content": f"Classify the sentiment of this text:\n\n{text}"}],
        system="Answer with exactly one word: positive, negative or neutral.",
    )
    answer = reply.text.strip().strip(".").lower()
    if answer == "positive":
        return "positive"
    if answer == "negative":
        return "negative"
    if answer == "neutral":
        return "neutral"
    raise ValueError(f"unexpected model output: {reply.text!r}")
