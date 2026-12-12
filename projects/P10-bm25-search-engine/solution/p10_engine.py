"""P10 reference solution: a BM25 search engine with a positional index, phrase queries, persistence and an HTTP API.

    python p10_engine.py evaluate                       # nDCG@10 against the reference BM25 on the benchmark
    python p10_engine.py serve --port 8010              # then: curl 'localhost:8010/search?q="battery life"+nova&k=5'

Standard library only, apart from the course's benchmark and metrics for evaluation.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import sys
import threading
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WORD = re.compile(r"[a-z0-9]+")
CODE = re.compile(r"\b[a-z]{2}-\d{4}\b")
STOP = frozenset("a an and are as at be by do does for from has have how i in is it of on or that the this to "
                 "what when where which who will with my can".split())


# --- Analysis ---------------------------------------------------------------------------------------------------------

def stem(word: str) -> str:
    if len(word) <= 3 or word.isdigit() or word.endswith(("ss", "us")):
        return word
    for suffix, replacement in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("ly", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: len(word) - len(suffix)] + replacement
    return word


def analyze(text: str, stopwords: bool = True) -> list[tuple[str, int]]:
    """(term, position) pairs. Positions count every word, including dropped stop words, so a phrase query
    'battery life' still requires the two words to be adjacent in the original text. Whole model codes are
    added as extra terms at the position of their first part."""
    words = WORD.findall(text.lower())
    out = [(stem(w), i) for i, w in enumerate(words) if not (stopwords and w in STOP)]
    lowered = text.lower()
    for match in CODE.finditer(lowered):
        position = len(WORD.findall(lowered[: match.start()]))
        out.append((match.group(0), position))
    return out


# --- The engine -----------------------------------------------------------------------------------------------------------

class SearchEngine:
    def __init__(self, k1: float = 1.2, b: float = 0.75, stopwords: bool = True) -> None:
        self.k1, self.b, self.stopwords = k1, b, stopwords
        self.postings: dict[str, dict[str, list[int]]] = defaultdict(dict)   # term -> doc -> positions
        self.doc_len: dict[str, int] = {}
        self.titles: dict[str, str] = {}
        self.lock = threading.Lock()                                          # writes from the HTTP server

    def __len__(self) -> int:
        return len(self.doc_len)

    def add(self, doc_id: str, text: str) -> None:
        with self.lock:
            if doc_id in self.doc_len:
                self._remove(doc_id)
            terms = analyze(text, self.stopwords)
            self.doc_len[doc_id] = len(terms)
            self.titles[doc_id] = text.split("\n", 1)[0][:120]
            for term, position in terms:
                self.postings[term].setdefault(doc_id, []).append(position)

    def _remove(self, doc_id: str) -> None:
        for term in [t for t, docs in self.postings.items() if doc_id in docs]:
            del self.postings[term][doc_id]
            if not self.postings[term]:
                del self.postings[term]
        del self.doc_len[doc_id]
        self.titles.pop(doc_id, None)

    def delete(self, doc_id: str) -> bool:
        with self.lock:
            if doc_id not in self.doc_len:
                return False
            self._remove(doc_id)
            return True

    def idf(self, term: str) -> float:
        n, N = len(self.postings.get(term, ())), len(self.doc_len)
        return math.log(1 + (N - n + 0.5) / (n + 0.5))

    # --- queries ---------------------------------------------------------------------------------------------------------

    @staticmethod
    def parse_query(query: str) -> tuple[list[str], list[str]]:
        """Split a query into quoted phrases and the remaining free text."""
        phrases = re.findall(r'"([^"]+)"', query)
        free = re.sub(r'"[^"]+"', " ", query)
        return phrases, free

    def phrase_docs(self, phrase: str) -> set[str]:
        """Documents containing the phrase's terms at consecutive positions (stop-word gaps respected)."""
        terms = analyze(phrase, self.stopwords)
        if not terms:
            return set(self.doc_len)
        first_term, first_pos = terms[0]
        candidates = set(self.postings.get(first_term, {}))
        for term, _ in terms[1:]:
            candidates &= set(self.postings.get(term, {}))
        found = set()
        for doc in candidates:
            later = [(set(self.postings[term][doc]), offset - first_pos) for term, offset in terms[1:]]
            if any(all(s + gap in positions for positions, gap in later) for s in self.postings[first_term][doc]):
                found.add(doc)
        return found

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """BM25 over all query terms (phrases included); documents must contain every quoted phrase."""
        phrases, _ = self.parse_query(query)
        required = None
        for phrase in phrases:
            docs = self.phrase_docs(phrase)
            required = docs if required is None else required & docs
        terms = [t for t, _ in analyze(query.replace('"', " "), self.stopwords)]
        average = sum(self.doc_len.values()) / len(self.doc_len) if self.doc_len else 1.0
        scores: dict[str, float] = defaultdict(float)
        for term in terms:
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc, positions in postings.items():
                if required is not None and doc not in required:
                    continue
                tf = len(positions)
                norm = 1 - self.b + self.b * self.doc_len[doc] / average
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        if required is not None:
            for doc in required:
                scores.setdefault(doc, 0.0)
        return heapq.nsmallest(k, scores.items(), key=lambda pair: (-pair[1], pair[0]))

    # --- persistence --------------------------------------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        data = {"k1": self.k1, "b": self.b, "stopwords": self.stopwords, "doc_len": self.doc_len, "titles": self.titles,
                "postings": self.postings}
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)                            # atomic: a crash never leaves a half-written index

    @classmethod
    def load(cls, path: Path) -> SearchEngine:
        data = json.loads(Path(path).read_text())
        engine = cls(data["k1"], data["b"], data["stopwords"])
        engine.doc_len, engine.titles = data["doc_len"], data["titles"]
        engine.postings = defaultdict(dict, data["postings"])
        return engine


# --- HTTP API -------------------------------------------------------------------------------------------------------------------

def make_handler(engine: SearchEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict) -> None:
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:                                     # noqa: N802 - required name
            url = urlparse(self.path)
            params = parse_qs(url.query)
            if url.path == "/health":
                return self._send(200, {"status": "ok", "documents": len(engine)})
            if url.path != "/search":
                return self._send(404, {"error": "not found"})
            query = params.get("q", [""])[0].strip()
            if not query:
                return self._send(400, {"error": "missing q"})
            try:
                k = min(100, max(1, int(params.get("k", ["10"])[0])))
            except ValueError:
                return self._send(400, {"error": "k must be an integer"})
            hits = engine.search(query, k)
            self._send(200, {"query": query, "results": [{"id": d, "score": round(s, 4), "title": engine.titles.get(d, "")}
                                                         for d, s in hits]})

        def do_POST(self) -> None:                                    # noqa: N802
            if urlparse(self.path).path != "/documents":
                return self._send(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                engine.add(str(body["id"]), str(body["text"]))
            except (ValueError, KeyError):
                return self._send(400, {"error": "expected JSON with id and text"})
            self._send(201, {"id": body["id"], "documents": len(engine)})

        def do_DELETE(self) -> None:                                  # noqa: N802
            parts = urlparse(self.path).path.strip("/").split("/")
            if len(parts) != 2 or parts[0] != "documents":
                return self._send(404, {"error": "not found"})
            self._send(200 if engine.delete(parts[1]) else 404, {"id": parts[1]})

        def log_message(self, *args) -> None:                         # quiet
            pass
    return Handler


def serve(engine: SearchEngine, port: int = 8010) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))


# --- Evaluation ------------------------------------------------------------------------------------------------------------------

def evaluate_against_reference(split: str = "test") -> dict[str, float]:
    from aicourse.bm25 import BM25
    from aicourse.ireval import evaluate
    from aicourse.searchdata import load_benchmark

    bench = load_benchmark()
    queries = bench.queries[split]
    ids = [q for q, _ in queries]
    engine = SearchEngine()
    for d, t in bench.docs.items():
        engine.add(d, t)
    ours = {q: [d for d, _ in engine.search(t, 100)] for q, t in queries}
    reference = BM25().add_all(bench.docs).run(queries)
    out = {"engine ndcg@10": evaluate(ours, bench.qrels, 10, ids)["ndcg@10"],
           "reference ndcg@10": evaluate(reference, bench.qrels, 10, ids)["ndcg@10"]}
    for kind in ("keyword", "paraphrase", "code"):
        chosen = [q for q in ids if bench.query_types[q] == kind]
        out[f"engine {kind}"] = evaluate(ours, bench.qrels, 10, chosen)["ndcg@10"]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("evaluate")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8010)
    s.add_argument("--index", type=Path)
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        for name, value in evaluate_against_reference().items():
            print(f"{name:22} {value:.3f}")
        return 0
    from aicourse.searchdata import load_benchmark
    engine = SearchEngine.load(args.index) if args.index and args.index.exists() else SearchEngine()
    if not len(engine):
        for d, t in load_benchmark().docs.items():
            engine.add(d, t)
    print(f"serving {len(engine)} documents on http://127.0.0.1:{args.port}")
    serve(engine, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
