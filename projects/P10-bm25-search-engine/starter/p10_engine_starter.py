"""P10 starter: a BM25 search engine with a positional index, phrase queries, persistence and an HTTP API.

Copy this file into your own repository as p10_engine.py and fill in the TODOs.
The brief is in ../README.md. Standard library only (plus the course benchmark and metrics for evaluation).

    python p10_engine.py evaluate
    python p10_engine.py serve --port 8010
"""
from __future__ import annotations

import argparse
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def analyze(text: str) -> list[tuple[str, int]]:
    # TODO: (term, position) pairs: lowercase, split, drop stop words (keeping original positions), stem,
    # and add whole model codes such as nv-1234 as extra terms.
    raise NotImplementedError


class SearchEngine:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        raise NotImplementedError     # TODO: postings term -> {doc: [positions]}, document lengths, titles, a lock

    def add(self, doc_id: str, text: str) -> None:
        raise NotImplementedError     # TODO: re-adding an id replaces the document

    def delete(self, doc_id: str) -> bool:
        raise NotImplementedError

    def phrase_docs(self, phrase: str) -> set[str]:
        raise NotImplementedError     # TODO: documents with the phrase's terms at consecutive positions

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        # TODO: BM25 over all query terms; documents must contain every "quoted phrase"; ties broken by id.
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError     # TODO: write atomically (temporary file, then rename)

    @classmethod
    def load(cls, path: Path) -> SearchEngine:
        raise NotImplementedError


def make_handler(engine: SearchEngine):
    class Handler(BaseHTTPRequestHandler):
        # TODO: GET /search?q=...&k=..., GET /health, POST /documents {"id", "text"}, DELETE /documents/<id>.
        # Return JSON, with 400 for bad input and 404 for unknown paths.
        pass
    return Handler


def serve(engine: SearchEngine, port: int = 8010) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))


def evaluate_against_reference(split: str = "test") -> dict[str, float]:
    # TODO: index aicourse.searchdata's benchmark, run its queries, and compare nDCG@10 with aicourse.bm25.
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("evaluate")
    sub.add_parser("serve")           # TODO: --port, --index
    args = parser.parse_args(argv)
    raise NotImplementedError(args.command)


if __name__ == "__main__":
    sys.exit(main())
