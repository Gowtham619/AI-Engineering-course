"""Shared RAG building blocks, built up in Track 8: chunks, a hybrid retriever, the answer step, evaluation.

    from aicourse.rag import section_chunks, Retriever, answer, evaluate_rag
    chunks = [c for g in docset.guides.values() for c in section_chunks(g.id, g.markdown())]
    retriever = Retriever(chunks)
    reply, used = answer("how long is the warranty on the Nova phone", retriever, llm, k=5)
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from aicourse.bm25 import BM25
from aicourse.embedder import CourseEmbedder
from aicourse.llm import LLM
from aicourse.reader import answer_correct, rag_prompt

INSTRUCTIONS = ("Cite the sources you use like [1]. If the sources do not contain the answer, say you don't know. "
                "Use only information about the product asked about.")


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    title: str = ""             # document title
    section: str = ""           # section heading, when known
    metadata: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.title} > {self.section}" if self.section else self.title


def section_chunks(doc_id: str, markdown: str) -> list[Chunk]:
    """One chunk per '## ' section of a Markdown document, labelled with the document title and the heading."""
    title = re.search(r"^# (.+)$", markdown, re.M).group(1).strip()
    chunks = []
    for i, block in enumerate(re.split(r"^## ", markdown, flags=re.M)[1:]):
        heading, _, body = block.partition("\n")
        chunks.append(Chunk(f"{doc_id}#{i}", doc_id, body.strip(), title, heading.strip()))
    return chunks


def table_rows_as_sentences(subject: str, body: str) -> str:
    """'| Weight | 173 g |' -> 'The weight of the Nova phone is 173 g.' (lesson 8.2): rows that name their subject."""
    out = []
    for line in body.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 2 and cells[0].lower() not in ("property", "---", ""):
            out.append(f"The {cells[0].lower()} of the {subject} is {cells[1]}.")
        elif not line.startswith("|"):
            out.append(line)
    return " ".join(out)


def guide_chunks(docset) -> list[Chunk]:
    """The standard index for lessons 8.4 onwards: one chunk per section of every guide (the clean Markdown
    version), with table rows rendered as sentences."""
    chunks = []
    for g in docset.guides.values():
        for c in section_chunks(g.id, g.markdown()):
            if "|" in c.text:
                c.text = table_rows_as_sentences(g.product, c.text)
            chunks.append(c)
    return chunks


class Retriever:
    """Hybrid retrieval (Track 7): z-scored BM25 and embedding scores, weighted. `contextual` prepends each chunk's
    document title and section to the text that is indexed (contextual retrieval, lesson 8.3)."""

    def __init__(self, chunks: list[Chunk], alpha: float = 0.5, contextual: bool = True,
                 model: CourseEmbedder | None = None) -> None:
        self.chunks, self.alpha, self.contextual = chunks, alpha, contextual
        self.model = model or CourseEmbedder.load()
        texts = [self.indexed_text(c) for c in chunks]
        self.bm25 = BM25().add_all({str(i): t for i, t in enumerate(texts)})
        self.vectors = self.model.encode(texts)

    def indexed_text(self, chunk: Chunk) -> str:
        return f"{chunk.label}\n{chunk.text}" if self.contextual else chunk.text

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        dense = self.vectors @ self.model.encode([query])[0]
        keyword = np.zeros(len(self.chunks))
        for i, score in self.bm25.search(query, len(self.chunks)):
            keyword[int(i)] = score
        z = lambda v: (v - v.mean()) / (v.std() or 1.0)
        scores = self.alpha * z(dense) + (1 - self.alpha) * z(keyword)
        return [self.chunks[i] for i in np.argsort(-scores, kind="stable")[:k]]


def answer(question: str, retriever: Retriever | None, llm: LLM, k: int = 5,
           instructions: str = INSTRUCTIONS) -> tuple[str, list[Chunk]]:
    """Retrieve, build the prompt, generate. With no retriever, the model answers closed book."""
    used = retriever.search(question, k) if retriever and k else []
    prompt = rag_prompt(question, [(c.label, c.text) for c in used], instructions)
    return llm.complete([{"role": "user", "content": prompt}], max_tokens=300).text, used


def supports_found(question, chunks: list[Chunk]) -> float:
    """Share of the question's supporting (document, section) pairs present among the chunks: retrieval recall.
    A chunk counts if it comes from the right document and contains the section's text or heading."""
    if not question.support:
        return 1.0
    hits = 0
    for doc_id, section in question.support:
        hits += any(c.doc_id == doc_id and (c.section == section or section.lower() in c.text.lower()
                                            or c.metadata.get("sections", ()) and section in c.metadata["sections"])
                    for c in chunks)
    return hits / len(question.support)


def evaluate_rag(questions, run) -> dict[str, dict[str, float]]:
    """`run(question) -> (reply, chunks)`. Returns answer accuracy and retrieval recall, overall and by question kind."""
    by_kind: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"accuracy": [], "recall": []})
    for q in questions:
        reply, chunks = run(q)
        for key in (q.kind, "all"):
            by_kind[key]["accuracy"].append(float(answer_correct(reply, q.answer)))
            if q.support:
                by_kind[key]["recall"].append(supports_found(q, chunks))
    return {kind: {name: (sum(v) / len(v) if v else float("nan")) for name, v in metrics.items()}
            for kind, metrics in by_kind.items()}


# --- Groundedness (lesson 8.5) -----------------------------------------------------------------------------------------

_STOP = set("the a an of is are was in on for to and or with it its this that does do has have by be as at from "
            "what which how long much many".split())


def _terms(text: str) -> set[str]:
    return {w.rstrip("s") if len(w) > 3 else w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower().replace("$", " "))}


def grounded(reply: str, question: str, chunks: list[Chunk]) -> bool:
    """Lesson 8.5's lexical check: a refusal, or an answer whose added words (beyond the question) all appear in
    one source. Cheap and strict: paraphrases raise false alarms, and negations can slip through."""
    if reply.startswith("I don't know"):
        return True
    claims = _terms(re.sub(r"\[\d+\]", "", reply)) - _terms(question) - _STOP
    return not claims or any(claims <= _terms(f"{c.label} {c.text}") for c in chunks)

