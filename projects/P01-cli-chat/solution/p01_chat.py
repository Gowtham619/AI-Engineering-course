"""P01 reference solution: a streaming terminal chat client.

    uv run python projects/P01-cli-chat/solution/p01_chat.py
    AICOURSE_LLM=claude uv run python projects/P01-cli-chat/solution/p01_chat.py --system "Be brief."

Design: ChatSession holds state and talks to the model. run() is the terminal
loop. Input and output are passed in as functions, so the whole program can be
tested without a terminal or a network.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from pathlib import Path

from aicourse.llm import LLM, LLMError, Message, get_llm

HELP = """Commands:
  /help          show this message
  /reset         clear the conversation
  /usage         show tokens used so far
  /save <file>   save the conversation as JSON
  /load <file>   replace the conversation with a saved one
  /quit          exit"""

NOTICES = {
    "max_tokens": "[reply cut off: it reached the output limit]",
    "refusal": "[the model declined this request]",
}


class ChatSession:
    def __init__(self, llm: LLM, system: str | None = None) -> None:
        self.llm = llm
        self.system = system
        self.messages: list[Message] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.last_stop_reason: str | None = None

    def send(self, text: str) -> Iterator[str]:
        """Send a user message and yield the reply as it streams.

        The history is updated only if the reply completes. If the call fails
        or the caller stops reading early, the user message is removed again,
        so the history always alternates user/assistant.
        """
        self.messages.append({"role": "user", "content": text})
        completed = False
        try:
            chunks: list[str] = []
            for chunk in self.llm.stream(self.messages, system=self.system):
                chunks.append(chunk)
                yield chunk
            reply = self.llm.last_reply
            self.messages.append({"role": "assistant", "content": "".join(chunks)})
            self.input_tokens += reply.input_tokens
            self.output_tokens += reply.output_tokens
            self.last_stop_reason = reply.stop_reason
            completed = True
        finally:
            if not completed:
                self.messages.pop()

    def reset(self) -> None:
        self.messages.clear()
        self.input_tokens = self.output_tokens = 0
        self.last_stop_reason = None

    def save(self, path: str | Path) -> None:
        data = {"system": self.system, "messages": self.messages}
        Path(path).write_text(json.dumps(data, indent=2))

    def load(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text())
        messages = data["messages"]
        roles = [m["role"] for m in messages]
        if roles != ["user", "assistant"] * (len(roles) // 2):
            raise ValueError("saved conversation must alternate user and assistant messages")
        self.reset()
        self.system = data.get("system")
        self.messages = [{"role": m["role"], "content": m["content"]} for m in messages]


def handle_command(session: ChatSession, line: str) -> str:
    """Run a slash command and return the text to show."""
    name, _, arg = line.strip().partition(" ")
    arg = arg.strip()
    if name == "/help":
        return HELP
    if name == "/reset":
        session.reset()
        return "Conversation cleared."
    if name == "/usage":
        turns = len(session.messages) // 2
        return (f"{turns} turn{'' if turns == 1 else 's'}, {session.input_tokens} input tokens, "
                f"{session.output_tokens} output tokens")
    if name in ("/save", "/load"):
        if not arg:
            return f"Usage: {name} <file>"
        try:
            getattr(session, name[1:])(arg)
        except (OSError, ValueError, KeyError) as e:
            return f"Could not {name[1:]} {arg}: {e}"
        return f"{'Saved to' if name == '/save' else 'Loaded'} {arg}"
    return f"Unknown command {name}. Type /help."


def run(session: ChatSession, read: Callable[[str], str] = input,
        write: Callable[..., None] = print) -> None:
    """The terminal loop. `read` and `write` have the signatures of input and print."""
    write("Chat started. Type /help for commands.")
    while True:
        try:
            line = read("> ").strip()
        except (EOFError, KeyboardInterrupt):
            write("")
            return
        if not line:
            continue
        if line == "/quit":
            return
        if line.startswith("/"):
            write(handle_command(session, line))
            continue
        try:
            for chunk in session.send(line):
                write(chunk, end="", flush=True)
            write("")
            if session.last_stop_reason in NOTICES:
                write(NOTICES[session.last_stop_reason])
        except LLMError as e:
            write(f"\n[error: {e}. Your message was not sent; try again.]")
        except KeyboardInterrupt:
            write("\n[interrupted]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a language model in the terminal.")
    parser.add_argument("--system", help="system prompt")
    parser.add_argument("--load", help="start from a saved conversation")
    args = parser.parse_args()
    session = ChatSession(get_llm(), system=args.system)
    if args.load:
        session.load(args.load)
    run(session)


if __name__ == "__main__":
    main()
