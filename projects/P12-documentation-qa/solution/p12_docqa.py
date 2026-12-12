"""P12 reference solution: documentation Q&A with RAG, from raw files to cited answers, proven by evaluation.

    python p12_docqa.py eval                       # the full evaluation against the thresholds
    python p12_docqa.py ask "what warranty does the Nova watch come with"

Answers come from aicourse.reader.SimReader unless AICOURSE_LLM=claude is set (which costs money): the
pipeline, the checks and the retrieval numbers are real; answer accuracy is the simulator's.
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser

from aicourse.docset import DocSet, load_docset
from aicourse.rag import Chunk, Retriever, grounded, table_rows_as_sentences
from aicourse.reader import SimReader, answer_correct, citations, rag_prompt

INSTRUCTIONS = ("Cite the sources you use like [1]. If the sources do not contain the answer, say you don't know. "
                "Use only information about the product asked about.")


# --- Ingestion: three formats to one structure ---------------------------------------------------------------------------

@dataclass
class Document:
    id: str
    title: str
    sections: list[tuple[str, str]]
    metadata: dict = field(default_factory=dict)


def _meta(title: str, text: str, fmt: str) -> dict:
    date = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    return {"format": fmt, "updated": date.group(1) if date else None, "product": title.removesuffix(" user guide")}


def parse_markdown(doc_id: str, text: str) -> Document:
    title = re.search(r"^# (.+)$", text, re.M).group(1).strip()
    sections = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, _, body = block.partition("\n")
        sections.append((heading.strip(), body.strip()))
    return Document(doc_id, title, sections, _meta(title, text, "markdown"))


class _HTML(HTMLParser):
    SKIP = {"nav", "footer", "script", "style"}

    def __init__(self) -> None:
        super().__init__()
        self.depth_skip, self.title, self.sections, self.current, self.row, self.in_cell = 0, "", [], None, [], False
        self.buffer, self.tag = "", ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.SKIP or "cookie" in (attrs.get("class") or "") + (attrs.get("id") or ""):
            self.depth_skip += 1
        self.tag = tag
        if tag in ("td", "th"):
            self.in_cell, self.buffer = True, ""
        elif tag == "tr":
            self.row = []

    def handle_endtag(self, tag):
        if tag in self.SKIP or (self.depth_skip and tag == "div"):
            self.depth_skip = max(0, self.depth_skip - 1)
            return
        if tag in ("td", "th"):
            self.row.append(self.buffer.strip())
            self.in_cell = False
        elif tag == "tr" and self.current is not None:
            self.current[1].append("| " + " | ".join(self.row) + " |")

    def handle_data(self, data):
        if self.depth_skip or not data.strip():
            return
        if self.in_cell:
            self.buffer += data
        elif self.tag == "h1":
            self.title = data.strip()
        elif self.tag == "h2":
            self.current = (data.strip(), [])
            self.sections.append(self.current)
        elif self.tag == "p" and self.current is not None:
            self.current[1].append(data.strip())
        elif self.tag == "p" and not self.sections:
            self.current_meta = data.strip()


def parse_html(doc_id: str, text: str) -> Document:
    parser = _HTML()
    parser.feed(text)
    sections = [(h, "\n".join(lines)) for h, lines in parser.sections]
    return Document(doc_id, parser.title, sections, _meta(parser.title, text, "html"))


def parse_pdf_text(doc_id: str, text: str) -> Document:
    lines = [line.rstrip() for line in text.replace("\f", "\n").splitlines()]
    counts: dict[str, int] = {}
    for line in lines:
        counts[line.strip()] = counts.get(line.strip(), 0) + 1
    repeated = {line for line, n in counts.items() if n >= 2 and line and not line.isupper()}
    kept = [line for line in lines if line.strip() not in repeated and not re.match(r"\s*Page \d+ of \d+", line)]
    joined: list[str] = []
    for line in kept:
        if joined and joined[-1].endswith("-") and line[:1].islower():
            joined[-1] = joined[-1][:-1] + line
        else:
            joined.append(line)
    title, sections, current = "", [], None
    for line in joined:
        stripped = line.strip()
        if not stripped:
            continue
        if not title and stripped.endswith("user guide"):
            title = stripped
        elif stripped.isupper() and len(stripped) > 3:
            current = (stripped.capitalize(), [])
            sections.append(current)
        elif current is not None:
            cells = re.split(r"\s{2,}", stripped)
            current[1].append("| " + " | ".join(cells) + " |" if len(cells) == 2 else stripped)
    out = []
    for heading, body in sections:
        text_lines, paragraph = [], []
        for line in body:
            if line.startswith("|"):
                if paragraph:
                    text_lines.append(" ".join(paragraph))
                    paragraph = []
                text_lines.append(line)
            else:
                paragraph.append(line)
        if paragraph:
            text_lines.append(" ".join(paragraph))
        out.append((heading, "\n".join(text_lines)))
    return Document(doc_id, title, out, _meta(title, text, "pdf"))


PARSERS = {"markdown": parse_markdown, "html": parse_html, "pdf": parse_pdf_text}


def ingest(docset: DocSet) -> list[Document]:
    return [PARSERS[docset.formats[gid]](gid, docset.raw(gid)) for gid in docset.guides]


def chunk(documents: list[Document]) -> list[Chunk]:
    """One chunk per section, table rows rendered as sentences that name the product, a content hash for sync."""
    chunks = []
    for d in documents:
        for i, (heading, body) in enumerate(d.sections):
            text = table_rows_as_sentences(d.metadata["product"], body) if "|" in body else body
            c = Chunk(f"{d.id}#{i}", d.id, text, d.title, heading.capitalize() if heading.isupper() else heading,
                      {**d.metadata, "hash": hashlib.sha256(text.encode()).hexdigest()[:16]})
            chunks.append(c)
    return chunks


# --- Answering ----------------------------------------------------------------------------------------------------------

@dataclass
class Answer:
    text: str
    sources: list[Chunk]
    citations_valid: bool
    grounded: bool


def _claims(reply: str, question: str) -> set[str]:
    words = lambda t: {w.rstrip("s") if len(w) > 3 else w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", t.lower().replace("$", " "))}
    stop = set("the a an of is are in on for to and or with it its does do has have by be as at what which how long much".split())
    return words(re.sub(r"\[\d+\]", "", reply)) - words(question) - stop


def edges_order(chunks: list[Chunk]) -> list[Chunk]:
    return chunks[0::2] + list(reversed(chunks[1::2]))


class DocQA:
    def __init__(self, docset: DocSet, llm=None, k: int = 5, alpha: float = 0.5) -> None:
        self.documents = ingest(docset)
        self.chunks = chunk(self.documents)
        self.retriever = Retriever(self.chunks, alpha=alpha)
        self.llm, self.k = llm or default_llm(), k

    def ask(self, question: str) -> Answer:
        sources = edges_order(self.retriever.search(question, self.k))
        prompt = rag_prompt(question, [(c.label, c.text) for c in sources], INSTRUCTIONS)
        reply = self.llm.complete([{"role": "user", "content": prompt}]).text
        claims = _claims(reply, question)
        supporting = [i + 1 for i, c in enumerate(sources) if claims and claims <= _claims(f"{c.label} {c.text}", "")]
        refused = reply.startswith("I don't know")
        cited = citations(reply)
        if not refused and claims and cited and supporting and any(n not in supporting for n in cited):
            reply = re.sub(r"\[\d+\]", f"[{supporting[0]}]", reply)            # repair wrong source numbers
            cited = citations(reply)
        valid = refused or not claims or (bool(cited) and all(n in supporting for n in cited))
        is_grounded = grounded(reply, question, sources)
        if not is_grounded:
            reply = "I don't know: the sources do not contain the answer."  # never return an unsupported claim
        return Answer(reply, sources, valid, is_grounded)


def default_llm():
    if os.environ.get("AICOURSE_LLM") == "claude":
        from aicourse.llm import ClaudeLLM
        return ClaudeLLM()
    return SimReader()


# --- Evaluation --------------------------------------------------------------------------------------------------------

THRESHOLDS = {"retrieval recall (answerable)": 0.90, "faithfulness": 0.95, "citation validity": 0.95,
              "single-fact correctness": 0.95, "unanswerable correctness": 0.85}


def split(questions, seed: int = 0):
    """Half the questions for tuning (dev), half for the final report (test), split by question id."""
    dev = [q for q in questions if int(hashlib.md5(f"{seed}{q.id}".encode()).hexdigest(), 16) % 2 == 0]
    return dev, [q for q in questions if q not in dev]


def evaluate(qa: DocQA, questions) -> dict:
    rows = []
    for q in questions:
        a = qa.ask(q.text)
        recall = (sum(any(c.doc_id == d and c.section.lower() == s.lower() for c in a.sources) for d, s in q.support)
                  / len(q.support)) if q.support else None
        rows.append((q, a, answer_correct(a.text, q.answer), recall))
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    by_kind = {kind: mean([c for q, _, c, _ in rows if q.kind == kind]) for kind in ("single", "multi", "compare", "unanswerable")}
    answered = [a for _, a, _, _ in rows if not a.text.startswith("I don't know")]
    return {"retrieval recall (answerable)": mean([r for q, _, _, r in rows if r is not None and q.kind != "multi"]),
            "retrieval recall (multi-hop)": mean([r for q, _, _, r in rows if q.kind == "multi"]),
            "faithfulness": mean([float(a.grounded) for _, a, _, _ in rows]),
            "citation validity": mean([float(a.citations_valid) for a in answered]),
            "single-fact correctness": by_kind["single"], "multi-hop correctness": by_kind["multi"],
            "comparison correctness": by_kind["compare"], "unanswerable correctness": by_kind["unanswerable"],
            "overall correctness": mean([float(c) for _, _, c, _ in rows]),
            "per question": [float(c) for _, _, c, _ in rows]}


def tune(docset, dev) -> tuple[int, float]:
    """Choose k and the fusion weight on development questions: highest correctness, then fewer passages."""
    best = None
    for k in (3, 5, 8):
        for alpha in (0.3, 0.5, 0.7):
            score = evaluate(DocQA(docset, k=k, alpha=alpha), dev)["overall correctness"]
            if best is None or score > best[0] + 1e-9:
                best = (score, k, alpha)
    return best[1], best[2]


def bootstrap(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def report(docset) -> dict:
    dev, test = split(docset.questions)
    k, alpha = tune(docset, dev)
    qa = DocQA(docset, k=k, alpha=alpha)
    r = evaluate(qa, test)
    print(f"{len(qa.documents)} documents ({', '.join(f'{n} {f}' for f, n in sorted(_count(qa.documents).items()))}) "
          f"-> {len(qa.chunks)} chunks; tuned on {len(dev)} dev questions: k={k}, alpha={alpha}")
    print(f"test set: {len(test)} questions\n")
    for name, value in r.items():
        if name == "per question":
            continue
        threshold = THRESHOLDS.get(name)
        verdict = "" if threshold is None else ("  PASS" if value >= threshold else "  FAIL") + f" (>= {threshold:.2f})"
        print(f"  {name:32} {value:.3f}{verdict}")
    lo, hi = bootstrap(r["per question"])
    print(f"\n  overall correctness 95% interval: [{lo:.3f}, {hi:.3f}]")
    return {"k": k, "alpha": alpha, **r}


def _count(documents):
    out: dict[str, int] = {}
    for d in documents:
        out[d.metadata["format"]] = out.get(d.metadata["format"], 0) + 1
    return out


if __name__ == "__main__":
    docset = load_docset()
    if len(sys.argv) > 2 and sys.argv[1] == "ask":
        a = DocQA(docset).ask(" ".join(sys.argv[2:]))
        print(a.text)
        for i, c in enumerate(a.sources, 1):
            print(f"  [{i}] {c.label} ({c.metadata['format']}, updated {c.metadata['updated']})")
    else:
        result = report(docset)
        failed = [n for n, t in THRESHOLDS.items() if result[n] < t]
        print("\nall thresholds met" if not failed else f"\nbelow threshold: {', '.join(failed)}")
        sys.exit(1 if failed else 0)
