"""Solutions for lesson 6.1.

    uv run python tracks/06-prompt-and-context-engineering/lessons/01-how-models-read-a-prompt/prompt_anatomy_solutions.py
"""
from __future__ import annotations

from prompt_anatomy import Message, conversation_cost


# 1. A second template ---------------------------------------------------------------------------------------

def render_inst(system: str | None, messages: list[Message]) -> str:
    """A different, real-world style of template: [INST] ... [/INST] around user turns, the system
    prompt folded into the first user turn. Same conversation, different tokens: use the template
    the model was trained with."""
    out, first = "<s>", True
    for m in messages:
        if m["role"] == "user":
            content = f"<<SYS>>\n{system}\n<</SYS>>\n\n{m['content']}" if (first and system) else m["content"]
            out += f"[INST] {content} [/INST]"
            first = False
        else:
            out += f" {m['content']} </s><s>"
    return out


# 2. Cost of a conversation in money -------------------------------------------------------------------------------

def conversation_dollars(turns: int, system_tokens: int, user_tokens: int, reply_tokens: int,
                         input_price: float, output_price: float, cached_fraction: float = 0.0,
                         cache_read_price_ratio: float = 0.1) -> float:
    """Total cost, optionally with a fraction of each request's input served from cache at a discount."""
    c = conversation_cost(turns, system_tokens, user_tokens, reply_tokens)
    effective_input = c.total_input_tokens * (1 - cached_fraction + cached_fraction * cache_read_price_ratio)
    return (effective_input * input_price + c.total_output_tokens * output_price) / 1e6


# 3. Summarize instead of dropping -----------------------------------------------------------------------------------

def compact_history(messages: list[Message], keep_last: int, summarize) -> list[Message]:
    """Replace everything except the last `keep_last` messages with one summary turn.
    `summarize(messages) -> str` would normally be a model call."""
    if len(messages) <= keep_last:
        return messages
    old, recent = messages[:-keep_last], messages[-keep_last:]
    if recent[0]["role"] == "assistant":
        old, recent = old + recent[:1], recent[1:]
    summary = {"role": "user", "content": f"Summary of the conversation so far: {summarize(old)}"}
    return [summary, {"role": "assistant", "content": "Understood."}] + recent


if __name__ == "__main__":
    chat = [{"role": "user", "content": "Where is my package?"},
            {"role": "assistant", "content": "It left yesterday."},
            {"role": "user", "content": "When will it arrive?"}]
    print(render_inst("Be brief.", chat))
    for cached in (0.0, 0.9):
        print(f"100-turn chat at $4/$20 per million tokens, {cached:.0%} of input cached: "
              f"${conversation_dollars(100, 2000, 100, 300, 4.0, 20.0, cached):.2f}")
    print(compact_history(chat * 3, keep_last=3, summarize=lambda ms: f"{len(ms)} earlier messages about a package"))
