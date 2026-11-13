import pytest

from aicourse.llm import LLMError, MockLLM, estimate_tokens, get_llm

HELLO = [{"role": "user", "content": "Hello there"}]


def test_default_provider_is_the_offline_mock(monkeypatch):
    monkeypatch.delenv("AICOURSE_LLM", raising=False)
    assert isinstance(get_llm(), MockLLM)


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError):
        get_llm("nope")


def test_mock_echoes_last_user_message():
    reply = MockLLM().complete(HELLO)
    assert reply.text == "[mock] You said: Hello there"
    assert reply.stop_reason == "end_turn"
    assert reply.input_tokens == estimate_tokens("Hello there")
    assert reply.output_tokens == estimate_tokens(reply.text)


def test_mock_scripted_responses_then_echo():
    llm = MockLLM(responses=["one", "two"])
    assert [llm.complete(HELLO).text for _ in range(3)] == [
        "one", "two", "[mock] You said: Hello there"]


def test_mock_records_calls_and_counts_system_prompt():
    llm = MockLLM()
    with_system = llm.complete(HELLO, system="Be brief.")
    without = llm.complete(HELLO)
    assert llm.calls[0]["system"] == "Be brief."
    assert with_system.input_tokens > without.input_tokens


def test_mock_truncates_at_max_tokens():
    reply = MockLLM(responses=["x" * 400]).complete(HELLO, max_tokens=10)
    assert reply.stop_reason == "max_tokens"
    assert len(reply.text) == 40


def test_mock_stream_reassembles_to_full_reply():
    llm = MockLLM(responses=["a few  words here"])
    chunks = list(llm.stream(HELLO))
    assert len(chunks) > 1
    assert "".join(chunks) == "a few  words here" == llm.last_reply.text


def test_mock_failures_then_success():
    llm = MockLLM(fail_times=1)
    with pytest.raises(LLMError):
        llm.complete(HELLO)
    assert llm.complete(HELLO).text


def test_mock_rejects_conversation_not_starting_with_user():
    with pytest.raises(LLMError):
        MockLLM().complete([{"role": "assistant", "content": "hi"}])
