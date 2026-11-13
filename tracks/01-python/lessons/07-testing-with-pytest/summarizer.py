"""Lesson 1.7: a small module written to be testable.

It touches four things tests cannot rely on: the file system, the clock, the
environment and a language model. Each is reachable through a seam that a test
can control.
"""
from __future__ import annotations

import datetime
import os
import re
from pathlib import Path

from aicourse.llm import LLM


def slugify(title: str) -> str:
    """ "Hello, World!" -> "hello-world". A pure function: the easiest kind to test."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if not slug:
        raise ValueError("title has no letters or digits")
    return slug


def load_documents(folder: Path) -> dict[str, str]:
    """Read every .txt file in a folder: {file stem: contents}, sorted by name."""
    return {path.stem: path.read_text() for path in sorted(folder.glob("*.txt"))}


def _today() -> datetime.date:
    """The clock, isolated in one small function so tests can replace it."""
    return datetime.date.today()


def report_name(prefix: str) -> str:
    return f"{slugify(prefix)}-{_today():%Y-%m-%d}.md"


def max_words_setting() -> int:
    """Read configuration from the environment, with a default and validation."""
    raw = os.environ.get("SUMMARY_MAX_WORDS", "50")
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"SUMMARY_MAX_WORDS must be a whole number, got {raw!r}") from None
    if value <= 0:
        raise ValueError("SUMMARY_MAX_WORDS must be positive")
    return value


def summarize(llm: LLM, text: str, max_words: int = 50) -> str:
    """Ask the model for a summary. The model is passed in, so tests pass a fake."""
    if not text.strip():
        raise ValueError("nothing to summarize")
    reply = llm.complete(
        [{"role": "user", "content": f"Summarize in at most {max_words} words:\n\n{text}"}],
        system="You write faithful, concise summaries.",
    )
    if reply.stop_reason != "end_turn":
        raise RuntimeError(f"summary incomplete: {reply.stop_reason}")
    return reply.text.strip()


def write_report(llm: LLM, folder: Path, out_dir: Path, prefix: str = "summary") -> Path:
    """Summarize every document in `folder` into one dated Markdown report."""
    documents = load_documents(folder)
    if not documents:
        raise FileNotFoundError(f"no .txt files in {folder}")
    max_words = max_words_setting()
    sections = [f"## {name}\n\n{summarize(llm, text, max_words)}\n"
                for name, text in documents.items()]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / report_name(prefix)
    path.write_text("\n".join(sections))
    return path
