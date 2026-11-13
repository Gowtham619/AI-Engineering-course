import pytest

from aicourse.llm import LLMError, MockLLM
from first_call_solutions import ask_with_retry, conversation_cost, trim_history


def msg(role, n):
    return {"role": role, "content": "x" * (n * 4)}  # n tokens by the 4-chars rule


def test_trim_keeps_most_recent_messages_within_budget():
    history = [msg("user", 10), msg("assistant", 10), msg("user", 10), msg("assistant", 10),
               msg("user", 10)]
    assert trim_history(history, 30) == history[2:]
    assert trim_history(history, 1000) == history


def test_trim_never_starts_with_an_assistant_message():
    history = [msg("user", 10), msg("assistant", 10), msg("user", 10)]
    assert trim_history(history, 20) == history[2:]  # assistant + user fit, assistant dropped
    assert trim_history(history, 5) == []


def test_retry_succeeds_after_failures_with_backoff():
    delays = []
    reply = ask_with_retry(MockLLM(fail_times=2), "hi", attempts=3, sleep=delays.append)
    assert reply.text == "[mock] You said: hi"
    assert delays == [1.0, 2.0]


def test_retry_gives_up_after_last_attempt():
    delays = []
    with pytest.raises(LLMError):
        ask_with_retry(MockLLM(fail_times=5), "hi", attempts=3, sleep=delays.append)
    assert delays == [1.0, 2.0]  # no sleep after the final failure


def test_conversation_cost():
    turns = [(100, 50), (250, 50), (400, 50)]
    assert conversation_cost(turns, 4.0, 20.0) == pytest.approx((750 * 4 + 150 * 20) / 1e6)
