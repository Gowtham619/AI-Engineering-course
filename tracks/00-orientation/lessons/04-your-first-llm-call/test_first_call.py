import pytest

from aicourse.llm import LLMError, MockLLM
from first_call import Conversation, ask, cost_usd, main


def test_ask_sends_one_user_message_and_the_system_prompt():
    llm = MockLLM(responses=["A token is a chunk of text."])
    reply = ask(llm, "What is a token?", system="Be brief.")
    assert reply.text == "A token is a chunk of text."
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "What is a token?"}]
    assert llm.calls[0]["system"] == "Be brief."


def test_conversation_resends_full_history_each_turn():
    llm = MockLLM(responses=["Hi Sam.", "Your name is Sam."])
    chat = Conversation(llm)
    chat.send("My name is Sam.")
    chat.send("What is my name?")
    assert [len(call["messages"]) for call in llm.calls] == [1, 3]
    assert llm.calls[1]["messages"][:2] == [
        {"role": "user", "content": "My name is Sam."},
        {"role": "assistant", "content": "Hi Sam."},
    ]
    assert [m["role"] for m in chat.messages] == ["user", "assistant", "user", "assistant"]


def test_input_tokens_grow_every_turn_because_history_is_resent():
    llm = MockLLM()
    chat = Conversation(llm)
    sizes = [chat.send("Tell me more about that topic please.").input_tokens for _ in range(3)]
    assert sizes[0] < sizes[1] < sizes[2]
    assert chat.input_tokens == sum(sizes)


def test_failed_call_leaves_history_unchanged():
    chat = Conversation(MockLLM(fail_times=1))
    with pytest.raises(LLMError):
        chat.send("hello")
    assert chat.messages == []
    chat.send("hello again")
    assert len(chat.messages) == 2


def test_cost_usd():
    # 1,000 input tokens at $4/M plus 500 output tokens at $20/M
    assert cost_usd(1_000, 500, 4.0, 20.0) == pytest.approx(0.014)
    assert cost_usd(0, 0, 4.0, 20.0) == 0


def test_demo_runs_offline(monkeypatch, capsys):
    monkeypatch.delenv("AICOURSE_LLM", raising=False)
    main()
    out = capsys.readouterr().out
    assert "Stop reason: end_turn" in out and "Streaming: " in out
