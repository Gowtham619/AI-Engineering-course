import json

import pytest

from aicourse.llm import LLMError, MockLLM
from p01_chat import ChatSession, handle_command, run


def play(session, lines):
    """Run the chat loop with scripted input; return everything written."""
    inputs = iter(lines)
    out = []

    def read(prompt):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    def write(text="", end="\n", flush=False):
        out.append(text + end)

    run(session, read, write)
    return "".join(out)


def test_multi_turn_conversation_keeps_history():
    llm = MockLLM(responses=["Hi Sam.", "Your name is Sam."])
    session = ChatSession(llm, system="Be brief.")
    out = play(session, ["My name is Sam.", "What is my name?", "/quit"])
    assert "Hi Sam." in out and "Your name is Sam." in out
    assert len(llm.calls[1]["messages"]) == 3
    assert llm.calls[1]["system"] == "Be brief."
    assert [m["role"] for m in session.messages] == ["user", "assistant"] * 2


def test_reply_is_streamed_in_chunks():
    session = ChatSession(MockLLM(responses=["one two three"]))
    assert list(session.send("go")) == ["one ", "two ", "three"]
    assert session.messages[-1] == {"role": "assistant", "content": "one two three"}


def test_error_is_reported_and_history_rolled_back():
    session = ChatSession(MockLLM(fail_times=1))
    out = play(session, ["hello", "hello again"])
    assert "[error:" in out
    assert [m["content"] for m in session.messages if m["role"] == "user"] == ["hello again"]


def test_abandoned_stream_rolls_back_history():
    session = ChatSession(MockLLM(responses=["a long reply here"]))
    stream = session.send("hi")
    next(stream)
    stream.close()
    assert session.messages == []


def test_usage_and_reset_commands():
    session = ChatSession(MockLLM())
    out = play(session, ["hello", "/usage", "/reset", "/usage"])
    assert "1 turn, " in out and "Conversation cleared." in out
    assert out.rstrip().endswith("0 turns, 0 input tokens, 0 output tokens")
    assert session.messages == []


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "chat.json"
    first = ChatSession(MockLLM(responses=["Hi Sam."]), system="Be brief.")
    play(first, ["My name is Sam.", f"/save {path}"])
    assert json.loads(path.read_text())["system"] == "Be brief."

    llm = MockLLM()
    second = ChatSession(llm)
    out = play(second, [f"/load {path}", "What is my name?"])
    assert f"Loaded {path}" in out
    assert second.system == "Be brief."
    assert llm.calls[0]["messages"][0]["content"] == "My name is Sam."


def test_load_rejects_bad_files(tmp_path):
    session = ChatSession(MockLLM())
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"messages": [{"role": "assistant", "content": "hi"}]}))
    assert "Could not load" in handle_command(session, f"/load {bad}")
    assert "Could not load" in handle_command(session, f"/load {tmp_path / 'missing.json'}")
    assert session.messages == []


def test_truncated_reply_is_flagged():
    class Truncating(MockLLM):
        def complete(self, messages, *, system=None, max_tokens=16000):
            return super().complete(messages, system=system, max_tokens=2)

    out = play(ChatSession(Truncating(responses=["a much longer reply than allowed"])), ["hi"])
    assert "[reply cut off" in out


def test_unknown_and_incomplete_commands():
    session = ChatSession(MockLLM())
    assert "Unknown command /nope" in handle_command(session, "/nope")
    assert handle_command(session, "/save") == "Usage: /save <file>"
    assert "/reset" in handle_command(session, "/help")


def test_blank_lines_are_ignored_and_eof_exits():
    llm = MockLLM()
    play(ChatSession(llm), ["", "   "])
    assert llm.calls == []


def test_send_raises_llm_error_to_callers():
    session = ChatSession(MockLLM(fail_times=1))
    with pytest.raises(LLMError):
        list(session.send("hi"))
