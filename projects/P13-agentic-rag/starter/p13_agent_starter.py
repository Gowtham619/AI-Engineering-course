"""P13 starter: agentic RAG on top of your P12 system.

Copy this file into your own repository as p13_agent.py, next to your p12_docqa.py, and fill in the TODOs.
The brief is in ../README.md.

    python p13_agent.py
"""
from __future__ import annotations

from aicourse.docset import load_docset  # noqa: F401
from aicourse.tooluse import ClaudeToolModel, Tool, ToolCall, Turn, run_tool_loop, tool  # noqa: F401

from p12_docqa import DocQA, split  # noqa: F401   your P12


class Tools:
    def __init__(self, qa: "DocQA") -> None:
        raise NotImplementedError     # TODO: remember what was retrieved; extract a product table from the documents

    def as_tools(self) -> list[Tool]:
        raise NotImplementedError     # TODO: search_docs, list_products, query_products (descriptions the model reads)


class AgentPolicy:
    """A ToolModel: decides the next tool call or the answer from the conversation so far. Start rule-based (it is
    testable and free); then, with the user's agreement to the cost, compare with ClaudeToolModel."""

    def step(self, system: str, messages: list[dict], tools: list[Tool]) -> Turn:
        raise NotImplementedError     # TODO


class AgenticQA:
    def __init__(self, qa: "DocQA") -> None:
        raise NotImplementedError

    def ask(self, question: str) -> dict:
        raise NotImplementedError     # TODO: run the loop with limits; apply P12's groundedness guard to the answer


def compare(docset) -> dict:
    raise NotImplementedError     # TODO: P12 and P13 on the same questions, by kind, with a paired test and call counts


if __name__ == "__main__":
    raise NotImplementedError
