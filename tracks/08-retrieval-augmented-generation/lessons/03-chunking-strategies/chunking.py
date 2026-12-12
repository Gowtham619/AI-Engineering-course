"""Lesson 8.3: chunking strategies, compared at an equal context budget.

    uv run python tracks/08-retrieval-augmented-generation/lessons/03-chunking-strategies/chunking.py

Every chunker works on the same text: each guide as "heading\\nbody" sections. Every chunk records which
sections it overlaps, so retrieval recall is measured exactly whatever the chunk boundaries.
"""
from __future__ import annotations

import re

import numpy as np

from aicourse.docset import load_docset
from aicourse.embedder import CourseEmbedder
from aicourse.llm import estimate_tokens
from aicourse.rag import Chunk, Retriever, answer, evaluate_rag


# --- The text every chunker sees ---------------------------------------------------------------------------------

def document_text(guide) -> tuple[str, list[tuple[int, int, str]]]:
    """The guide as plain text, and the character span of each section."""
    parts, spans, position = [], [], 0
    for heading, body in guide.sections():
        block = f"{heading}\n{body}\n\n"
        spans.append((position, position + len(block), heading))
        parts.append(block)
        position += len(block)
    return "".join(parts), spans


def make_chunk(guide, text: str, start: int, end: int, spans, i: int, section: str = "") -> Chunk:
    overlapping = [h for a, b, h in spans if a < end and b > start]
    return Chunk(f"{guide.id}#{i}", guide.id, text[start:end].strip(), f"{guide.product} user guide",
                 section or (overlapping[0] if overlapping else ""), {"sections": overlapping})


# --- Chunkers --------------------------------------------------------------------------------------------------------

def fixed(guide, size: int = 300, overlap: int = 0) -> list[Chunk]:
    """Windows of `size` characters, ignoring structure: may cut sentences, tables and sections in half."""
    text, spans = document_text(guide)
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if text[start:end].strip():
            chunks.append(make_chunk(guide, text, start, end, spans, len(chunks)))
        if end == len(text):
            break
        start += size - overlap
    return chunks


def recursive(guide, size: int = 300, separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ")) -> list[Chunk]:
    """Split on the coarsest separator that keeps pieces under `size`, then merge neighbours up to `size`:
    paragraphs first, then lines, then sentences, then words (the strategy most frameworks use by default)."""
    text, spans = document_text(guide)

    def split(start: int, end: int, level: int) -> list[tuple[int, int]]:
        if end - start <= size or level == len(separators):
            return [(start, end)]
        sep, pieces, cursor = separators[level], [], start
        while cursor < end:
            found = text.find(sep, cursor, end)
            stop = end if found == -1 else found + len(sep)
            pieces += split(cursor, stop, level + 1) if stop - cursor > size else [(cursor, stop)]
            cursor = stop
        return pieces

    merged: list[tuple[int, int]] = []
    for a, b in split(0, len(text), 0):
        if merged and b - merged[-1][0] <= size:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [make_chunk(guide, text, a, b, spans, i) for i, (a, b) in enumerate(merged) if text[a:b].strip()]


def by_section(guide) -> list[Chunk]:
    """One chunk per section: boundaries where the author put them."""
    text, spans = document_text(guide)
    return [make_chunk(guide, text, a, b, spans, i, h) for i, (a, b, h) in enumerate(spans)]


def semantic(guide, model: CourseEmbedder, threshold: float = 0.5, min_chars: int = 0) -> list[Chunk]:
    """Split between consecutive sentences whose embeddings are dissimilar (cosine below `threshold`):
    a new chunk starts where the topic appears to change, but never before it has `min_chars` characters."""
    text, spans = document_text(guide)
    bounds = [(m.start(), m.end()) for m in re.finditer(r"[^.\n]+(?:\.|\n|$)", text) if m.group().strip()]
    vectors = model.encode([text[a:b] for a, b in bounds])
    chunks, start = [], bounds[0][0]
    for i in range(1, len(bounds)):
        if float(vectors[i - 1] @ vectors[i]) < threshold and bounds[i - 1][1] - start >= min_chars:
            chunks.append((start, bounds[i - 1][1]))
            start = bounds[i][0]
    chunks.append((start, bounds[-1][1]))
    return [make_chunk(guide, text, a, b, spans, i) for i, (a, b) in enumerate(chunks)]


# --- Comparing at an equal context budget --------------------------------------------------------------------------------

def evaluate_chunker(docset, chunks: list[Chunk], budget: int = 200, contextual: bool = True) -> dict:
    """Retrieve as many chunks as fit in `budget` tokens on average (rounded down), so no chunker wins by
    showing more text."""
    average = sum(estimate_tokens(c.text) for c in chunks) / len(chunks)
    k = max(1, int(budget // average))             # never exceed the budget
    retriever = Retriever(chunks, contextual=contextual)
    from aicourse.reader import SimReader
    llm = SimReader()
    result = evaluate_rag(docset.questions, lambda q: answer(q.text, retriever, llm, k))
    return {"chunks": len(chunks), "tokens": average, "k": k, **result}


if __name__ == "__main__":
    docset, model = load_docset(), CourseEmbedder.load()
    guides = list(docset.guides.values())
    chunkers = {"fixed 150 characters": lambda g: fixed(g, 150), "fixed 300 characters": lambda g: fixed(g, 300),
                "fixed 600 characters": lambda g: fixed(g, 600), "fixed 300, overlap 60": lambda g: fixed(g, 300, 60),
                "recursive, up to 300": lambda g: recursive(g, 300), "one per section": by_section,
                "semantic (threshold 0.5)": lambda g: semantic(g, model),
                "semantic, at least 200 chars": lambda g: semantic(g, model, 0.5, 200)}
    print("context budget about 200 tokens per question; k = the most chunks that fit the budget\n")
    print(f"{'chunker':26} {'chunks':>7} {'tokens':>7} {'k':>3} {'recall':>7} {'all':>6} {'single':>7} {'multi':>6} {'compare':>8}")
    for label, chunker in chunkers.items():
        chunks = [c for g in guides for c in chunker(g)]
        r = evaluate_chunker(docset, chunks)
        print(f"{label:26} {r['chunks']:>7} {r['tokens']:>7.0f} {r['k']:>3} {r['all']['recall']:>7.2f} {r['all']['accuracy']:>6.2f} "
              f"{r['single']['accuracy']:>7.2f} {r['multi']['accuracy']:>6.2f} {r['compare']['accuracy']:>8.2f}")

    print("\ncontextual retrieval (document title and section prepended to the indexed text):")
    for label in ("fixed 300 characters", "one per section"):
        chunks = [c for g in guides for c in chunkers[label](g)]
        off, on = evaluate_chunker(docset, chunks, contextual=False), evaluate_chunker(docset, chunks, contextual=True)
        print(f"  {label:24} recall {off['all']['recall']:.2f} -> {on['all']['recall']:.2f}, "
              f"accuracy {off['all']['accuracy']:.2f} -> {on['all']['accuracy']:.2f}")
