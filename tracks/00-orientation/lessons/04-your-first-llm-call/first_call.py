"""Lesson 0.4: single calls, multi-turn conversations and cost.

Run it (offline mock by default):

    uv run python tracks/00-orientation/lessons/04-your-first-llm-call/first_call.py

Against a real model:

    AICOURSE_LLM=claude uv run python tracks/00-orientation/lessons/04-your-first-llm-call/first_call.py
"""
from __future__ import annotations

from aicourse.llm import LLM, Message, Reply, get_llm


def ask(llm: LLM, question: str, system: str | None = None) -> Reply:
    """One question, one answer, no memory."""
    return llm.complete([{"role": "user", "content": question}], system=system)


class Conversation:
    """A multi-turn conversation.

    The model has no memory between calls. The conversation "remembers" only
    because we keep the history and send all of it again every turn.
    """

    def __init__(self, llm: LLM, system: str | None = None) -> None:
        self.llm = llm
        self.system = system
        self.messages: list[Message] = []
        self.input_tokens = 0
        self.output_tokens = 0

    def send(self, text: str) -> Reply:
        self.messages.append({"role": "user", "content": text})
        try:
            reply = self.llm.complete(self.messages, system=self.system)
        except Exception:
            self.messages.pop()  # keep the history valid if the call failed
            raise
        self.messages.append({"role": "assistant", "content": reply.text})
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        return reply


def cost_usd(input_tokens: int, output_tokens: int,
             input_price: float, output_price: float) -> float:
    """Cost of a call. Prices are in dollars per million tokens."""
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def main() -> None:
    llm = get_llm()

    reply = ask(llm, "In one sentence, what is a token?")
    print(f"Answer: {reply.text}")
    print(f"Tokens: {reply.input_tokens} in, {reply.output_tokens} out. "
          f"Stop reason: {reply.stop_reason}. Model: {reply.model}\n")

    chat = Conversation(llm, system="You are a concise tutor.")
    chat.send("My name is Sam.")
    print(f"Follow-up: {chat.send('What is my name?').text}")
    print(f"Conversation total: {chat.input_tokens} in, {chat.output_tokens} out\n")

    print("Streaming: ", end="")
    for chunk in llm.stream([{"role": "user", "content": "Count from one to five."}]):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
