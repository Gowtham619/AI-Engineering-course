"""P01 starter: a streaming terminal chat client.

Copy this file into your own repository as p01_chat.py and fill in the TODOs.
The brief is in ../README.md. Write your tests as you go, using MockLLM.

    uv run python p01_chat.py
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

from aicourse.llm import LLM, Message, get_llm


class ChatSession:
    """Holds the conversation and talks to the model. No printing in here."""

    def __init__(self, llm: LLM, system: str | None = None) -> None:
        self.llm = llm
        self.system = system
        self.messages: list[Message] = []
        self.input_tokens = 0
        self.output_tokens = 0

    def send(self, text: str) -> Iterator[str]:
        """Send a user message and yield the reply as it streams.

        TODO: append the user message, stream the reply with self.llm.stream,
        then record the assistant message and the token usage
        (self.llm.last_reply). Decide what the history should look like if the
        call fails partway.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """TODO: clear the conversation and the usage counters."""
        raise NotImplementedError

    def save(self, path: str | Path) -> None:
        """TODO: write the system prompt and messages to a JSON file."""
        raise NotImplementedError

    def load(self, path: str | Path) -> None:
        """TODO: replace the conversation with a saved one. Validate the file."""
        raise NotImplementedError


def handle_command(session: ChatSession, line: str) -> str:
    """TODO: run /help, /reset, /usage, /save <file>, /load <file>; return the text to show."""
    raise NotImplementedError


def run(session: ChatSession, read: Callable[[str], str] = input,
        write: Callable[..., None] = print) -> None:
    """The terminal loop.

    `read` and `write` default to input and print. Taking them as parameters
    lets your tests drive the loop with scripted input.

    TODO: read a line; exit on /quit or end of input; dispatch slash commands;
    otherwise stream the reply. Report errors without crashing.
    """
    raise NotImplementedError


def main() -> None:
    # TODO: add --system and --load options with argparse.
    run(ChatSession(get_llm()))


if __name__ == "__main__":
    main()
