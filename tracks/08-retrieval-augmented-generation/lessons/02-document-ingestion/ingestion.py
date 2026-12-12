"""Lesson 8.2: turning documents as they arrive (Markdown, HTML, text extracted from PDFs) into clean sections.

    uv run python tracks/08-retrieval-augmented-generation/lessons/02-document-ingestion/ingestion.py

Each parser returns a Document: a title, metadata and a list of (heading, body) sections. Standard library only.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser

from aicourse.docset import load_docset
from aicourse.rag import Chunk, Retriever, answer, evaluate_rag
from aicourse.reader import SimReader


@dataclass
class Document:
    id: str
    title: str
    sections: list[tuple[str, str]]
    metadata: dict = field(default_factory=dict)

    def chunks(self) -> list[Chunk]:
        return [Chunk(f"{self.id}#{i}", self.id, body, self.title, heading, dict(self.metadata))
                for i, (heading, body) in enumerate(self.sections)]


DATE = re.compile(r"Last updated:\s*(\d{4}-\d{2}-\d{2})")
PRODUCT = re.compile(r"^(.*?) user guide", re.IGNORECASE)


def metadata_from(title: str, text: str, source_format: str) -> dict:
    found = DATE.search(text)
    product = PRODUCT.search(title)
    return {"format": source_format, "updated": found.group(1) if found else None,
            "product": product.group(1).strip() if product else None}


# --- Markdown --------------------------------------------------------------------------------------------------------

def parse_markdown(doc_id: str, text: str) -> Document:
    title = re.search(r"^# (.+)$", text, re.M).group(1).strip()
    sections = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, _, body = block.partition("\n")
        sections.append((heading.strip(), body.strip()))
    return Document(doc_id, title, sections, metadata_from(title, text, "markdown"))


# --- HTML ------------------------------------------------------------------------------------------------------------

class _Extractor(HTMLParser):
    """Collects headings, paragraphs and table rows from <main>, skipping navigation, banners, footers and scripts."""

    SKIP = {"nav", "footer", "script", "style", "head"}

    def __init__(self) -> None:
        super().__init__()
        self.skipping = 0
        self.blocks: list[tuple[str, str]] = []                # (kind, text): h1, h2, p, row, meta
        self.current: list[str] = []
        self.kind: str | None = None
        self.row: list[str] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.SKIP or "cookie" in (attrs.get("class") or ""):
            self.skipping += 1
        elif tag in ("h1", "h2", "p"):
            self.kind, self.current = ("meta" if attrs.get("class") == "meta" else tag), []
        elif tag == "tr":
            self.row = []
        elif tag == "td":
            self.cell = []

    def handle_endtag(self, tag):
        if tag in self.SKIP or (tag == "div" and self.skipping):
            self.skipping = max(0, self.skipping - 1)
        elif tag in ("h1", "h2", "p") and self.kind:
            if not self.skipping:
                self.blocks.append((self.kind, " ".join("".join(self.current).split())))
            self.kind = None
        elif tag == "td" and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and not self.skipping:
            self.blocks.append(("row", "| " + " | ".join(self.row) + " |"))

    def handle_data(self, data):
        if self.skipping:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif self.kind:
            self.current.append(data)


def parse_html(doc_id: str, html: str) -> Document:
    extractor = _Extractor()
    extractor.feed(html)
    title, meta_text, sections, heading, body = "", "", [], None, []
    for kind, text in extractor.blocks:
        if kind == "h1":
            title = text
        elif kind == "meta":
            meta_text = text
        elif kind == "h2":
            if heading:
                sections.append((heading, "\n".join(body)))
            heading, body = text, []
        elif heading:
            body.append(text)
    if heading:
        sections.append((heading, "\n".join(body)))
    return Document(doc_id, title, sections, metadata_from(title, meta_text, "html"))


# --- Text extracted from a PDF ------------------------------------------------------------------------------------------

def parse_pdf_text(doc_id: str, text: str) -> Document:
    """Undo what PDF extraction does: drop running headers and page numbers, rejoin words hyphenated across lines,
    recognise ALL-CAPS lines as headings, and turn space-aligned table rows back into rows."""
    lines = [line.rstrip() for line in text.replace("\f", "\n").split("\n")]
    counts = Counter(line for line in lines if line.strip())
    repeated = {line for line, n in counts.items() if n >= 2 and not line.isupper()}     # running headers
    lines = [line for line in lines if line not in repeated and not re.fullmatch(r"Page \d+ of \d+", line.strip())]
    joined: list[str] = []
    for line in lines:                                          # rejoin "cove-" + "red." across a line break
        if joined and joined[-1].endswith("-") and line and line[0].islower():
            joined[-1] = joined[-1][:-1] + line
        else:
            joined.append(line)
    title = joined[0].strip() if joined else doc_id
    for i, line in enumerate(joined):
        if line.strip().endswith("user guide"):
            title = line.strip()
            break
    sections, heading, body = [], None, []
    for line in joined:
        stripped = line.strip()
        if stripped and stripped.isupper() and len(stripped) > 3 and not re.search(r"\d", stripped):
            if heading:
                sections.append((heading, _join_body(body)))
            heading, body = stripped.capitalize(), []
        elif heading is not None and stripped:
            body.append(stripped)
    if heading:
        sections.append((heading, _join_body(body)))
    return Document(doc_id, title, sections, metadata_from(title, text, "pdf"))


def _join_body(lines: list[str]) -> str:
    """Table rows (two columns separated by two or more spaces) become '| a | b |'; prose lines are joined."""
    out, prose = [], []
    for line in lines:
        cells = re.split(r"\s{2,}", line)
        if len(cells) == 2:
            if prose:
                out.append(" ".join(prose))
                prose = []
            out.append(f"| {cells[0]} | {cells[1]} |")
        else:
            prose.append(line)
    if prose:
        out.append(" ".join(prose))
    return "\n".join(out)


JUNK = re.compile(r"(<[a-z/][^>]*>|cookie|copyright|page \d+ of \d+|example devices ltd -)", re.IGNORECASE)
PARSERS = {"markdown": parse_markdown, "html": parse_html, "pdf": parse_pdf_text}


def ingest(docset) -> list[Document]:
    return [PARSERS[docset.formats[gid]](gid, docset.raw(gid)) for gid in docset.guides]


# --- The naive alternative: index the raw text ------------------------------------------------------------------------------

def fixed_chunks(doc_id: str, text: str, size: int = 400, overlap: int = 50) -> list[Chunk]:
    chunks, start, i = [], 0, 0
    while start < len(text):
        chunks.append(Chunk(f"{doc_id}@{i}", doc_id, text[start:start + size], doc_id))
        start += size - overlap
        i += 1
    return chunks


def naive_ingest(docset) -> list[Chunk]:
    """What happens without parsing: the raw file, markup and boilerplate included, cut into fixed windows."""
    return [c for gid in docset.guides for c in fixed_chunks(gid, docset.raw(gid))]


def clean_fixed(docset) -> list[Chunk]:
    """Parsed and cleaned, but still cut into fixed windows, without section boundaries."""
    chunks = []
    for doc in ingest(docset):
        text = "\n".join(f"{h}\n{b}" for h, b in doc.sections)
        for c in fixed_chunks(doc.id, text):
            c.title = doc.title
            chunks.append(c)
    return chunks


def evaluate_by_format(docset, chunks: list[Chunk], k: int = 5) -> dict[str, dict[str, float]]:
    retriever, llm = Retriever(chunks), SimReader()
    out = {}
    for fmt in ("markdown", "html", "pdf"):
        questions = [q for q in docset.questions if q.kind == "single" and docset.formats[q.support[0][0]] == fmt]
        r = evaluate_rag(questions, lambda q: answer(q.text, retriever, llm, k))
        out[fmt] = r["all"]
    return out


if __name__ == "__main__":
    docset = load_docset()
    docs = ingest(docset)
    pdf = next(d for d in docs if d.metadata["format"] == "pdf")
    print(f"a PDF guide after parsing: title {pdf.title!r}, metadata {pdf.metadata}")
    for heading, body in pdf.sections[1:4]:
        print(f"  [{heading}] {body[:110]!r}")
    html = next(d for d in docs if d.metadata["format"] == "html")
    print(f"an HTML guide: {len(html.sections)} sections; boilerplate left: "
          f"{any('cookie' in b.lower() or 'copyright' in b.lower() for _, b in html.sections)}")

    print(f"\nsingle-fact questions, top 5, by the format the guide was published in:")
    print(f"{'ingestion':34} {'markdown':>16} {'html':>16} {'pdf':>16}")
    print(f"{'':34} {'recall  correct':>16} {'recall  correct':>16} {'recall  correct':>16}")
    for label, chunks in (("raw files, fixed 400-character chunks", naive_ingest(docset)),
                          ("parsed, fixed 400-character chunks", clean_fixed(docset))):
        r = evaluate_by_format(docset, chunks)
        print(f"{label:34} " + " ".join(f"{r[f]['recall']:>7.2f} {r[f]['accuracy']:>8.2f}" for f in ("markdown", "html", "pdf")))

    print("\nwhat reaches the index:")
    for label, chunks in (("raw", naive_ingest(docset)), ("parsed", clean_fixed(docset))):
        junk = sum(bool(JUNK.search(c.text)) for c in chunks)
        print(f"  {label:7} {len(chunks):>4} chunks, {sum(len(c.text) for c in chunks):>7,} characters, "
              f"{junk} chunks containing markup, banners, footers or page furniture")
