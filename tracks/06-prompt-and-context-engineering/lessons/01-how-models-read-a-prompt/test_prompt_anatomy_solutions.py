import pytest

from prompt_anatomy_solutions import compact_history, conversation_dollars, render_inst


def test_render_inst():
    text = render_inst("Be brief.", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                                     {"role": "user", "content": "Bye"}])
    assert text == "<s>[INST] <<SYS>>\nBe brief.\n<</SYS>>\n\nHi [/INST] Hello </s><s>[INST] Bye [/INST]"


def test_conversation_dollars_and_caching():
    plain = conversation_dollars(1, 1000, 0, 1000, 4.0, 20.0)
    assert plain == pytest.approx((1000 * 4 + 1000 * 20) / 1e6)
    assert conversation_dollars(50, 2000, 100, 300, 4, 20, 0.9) < 0.4 * conversation_dollars(50, 2000, 100, 300, 4, 20)


def test_compact_history():
    chat = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(9)]
    out = compact_history(chat, keep_last=3, summarize=lambda ms: f"{len(ms)} messages")
    assert out[0]["content"].endswith("6 messages") and out[-1] == chat[-1]
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant", "user"]
    assert compact_history(chat[:2], 3, str) == chat[:2]
