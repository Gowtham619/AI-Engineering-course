"""A small provider-agnostic LLM client used by every lesson that calls a model.

    from aicourse.llm import get_llm

    llm = get_llm()                      # MockLLM unless AICOURSE_LLM=claude
    reply = llm.complete([{"role": "user", "content": "Hello"}])
    print(reply.text, reply.input_tokens, reply.output_tokens)

    for chunk in llm.stream([{"role": "user", "content": "Hello"}]):
        print(chunk, end="")
    print(llm.last_reply.stop_reason)

The default is the offline mock, so tests and first runs never need an API key
or spend money. Set AICOURSE_LLM=claude to talk to a real model.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

Message = dict[str, str]  # {"role": "user" | "assistant", "content": "..."}

DEFAULT_MAX_TOKENS = 16000


class LLMError(Exception):
    """A model call failed. Wraps provider-specific errors so callers catch one type."""


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str  # "end_turn", "max_tokens", "refusal", ...
    model: str


class LLM(Protocol):
    """What every provider adapter implements."""

    last_reply: Reply | None

    def complete(self, messages: list[Message], *, system: str | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS) -> Reply: ...

    def stream(self, messages: list[Message], *, system: str | None = None,
               max_tokens: int = DEFAULT_MAX_TOKENS) -> Iterator[str]:
        """Yield text as it is generated. Afterwards, last_reply holds the full Reply."""
        ...


def estimate_tokens(text: str) -> int:
    """A rough token count: about four characters per token for English text.

    Only the mock uses this. Real providers report exact counts.
    """
    return max(1, round(len(text) / 4)) if text else 0


class MockLLM:
    """A deterministic offline stand-in for a model.

    By default it echoes the last user message. Pass `responses` to script the
    replies in order, and `fail_times` to make the first calls raise LLMError.
    Every call's arguments are recorded in `calls` for assertions.
    """

    model = "mock"

    def __init__(self, responses: list[str] | None = None, fail_times: int = 0) -> None:
        self._responses = list(responses or [])
        self._fail_times = fail_times
        self.calls: list[dict] = []
        self.last_reply: Reply | None = None

    def complete(self, messages: list[Message], *, system: str | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS) -> Reply:
        self.calls.append({"messages": [dict(m) for m in messages], "system": system,
                           "max_tokens": max_tokens})
        if self._fail_times > 0:
            self._fail_times -= 1
            raise LLMError("mock failure")
        if not messages or messages[0]["role"] != "user":
            raise LLMError("the first message must have role 'user'")

        text = self._responses.pop(0) if self._responses else (
            f"[mock] You said: {messages[-1]['content']}")
        stop_reason = "end_turn"
        if estimate_tokens(text) > max_tokens:  # behave like a real model: cut off, don't fail
            text, stop_reason = text[: max_tokens * 4], "max_tokens"

        prompt = (system or "") + "".join(m["content"] for m in messages)
        self.last_reply = Reply(text, estimate_tokens(prompt), estimate_tokens(text),
                                stop_reason, self.model)
        return self.last_reply

    def stream(self, messages: list[Message], *, system: str | None = None,
               max_tokens: int = DEFAULT_MAX_TOKENS) -> Iterator[str]:
        reply = self.complete(messages, system=system, max_tokens=max_tokens)
        words = reply.text.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "


class ClaudeLLM:
    """Adapter for the Claude API. Needs `uv sync --extra claude` and credentials
    in the environment (ANTHROPIC_API_KEY)."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium") -> None:
        try:
            import anthropic
        except ImportError as e:
            raise LLMError("install the SDK first: uv sync --extra claude") from e
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.last_reply: Reply | None = None

    def _params(self, messages: list[Message], system: str | None, max_tokens: int) -> dict:
        params = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "output_config": {"effort": self.effort},
            # If a safety classifier declines a request, let the API retry it on a
            # fallback model instead of returning a refusal.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if system:
            params["system"] = system
        return params

    def _reply(self, message) -> Reply:
        # A response is a list of content blocks; only some of them are text.
        text = "".join(block.text for block in message.content if block.type == "text")
        self.last_reply = Reply(text, message.usage.input_tokens, message.usage.output_tokens,
                                message.stop_reason, message.model)
        return self.last_reply

    def complete(self, messages: list[Message], *, system: str | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS) -> Reply:
        try:
            message = self.client.beta.messages.create(**self._params(messages, system, max_tokens))
        except self._anthropic.APIError as e:
            raise LLMError(str(e)) from e
        return self._reply(message)

    def stream(self, messages: list[Message], *, system: str | None = None,
               max_tokens: int = DEFAULT_MAX_TOKENS) -> Iterator[str]:
        try:
            with self.client.beta.messages.stream(
                    **self._params(messages, system, max_tokens)) as stream:
                yield from stream.text_stream
                message = stream.get_final_message()
        except self._anthropic.APIError as e:
            raise LLMError(str(e)) from e
        self._reply(message)


def get_llm(provider: str | None = None) -> LLM:
    """Return the LLM named by `provider` or the AICOURSE_LLM environment variable."""
    provider = (provider or os.environ.get("AICOURSE_LLM", "mock")).lower()
    if provider == "mock":
        return MockLLM()
    if provider == "claude":
        return ClaudeLLM()
    raise ValueError(f"unknown LLM provider {provider!r}; use 'mock' or 'claude'")
