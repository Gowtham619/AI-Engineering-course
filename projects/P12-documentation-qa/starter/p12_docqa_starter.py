"""P12 starter: documentation Q&A with RAG, from raw files to cited answers, proven by evaluation.

Copy this file into your own repository as p12_docqa.py and fill in the TODOs. The brief is in ../README.md.

    python p12_docqa.py eval
    python p12_docqa.py ask "what warranty does the Nova watch come with"
"""
from __future__ import annotations

from dataclasses import dataclass, field

from aicourse.docset import DocSet, load_docset  # noqa: F401
from aicourse.rag import Chunk, Retriever, grounded, table_rows_as_sentences  # noqa: F401
from aicourse.reader import SimReader, answer_correct, citations, rag_prompt  # noqa: F401


@dataclass
class Document:
    id: str
    title: str
    sections: list[tuple[str, str]]
    metadata: dict = field(default_factory=dict)


def parse_markdown(doc_id: str, text: str) -> Document:
    raise NotImplementedError     # TODO


def parse_html(doc_id: str, text: str) -> Document:
    raise NotImplementedError     # TODO: drop navigation, cookie banner and footer; keep table rows together


def parse_pdf_text(doc_id: str, text: str) -> Document:
    raise NotImplementedError     # TODO: running headers, page numbers, hyphenation, ALL-CAPS headings, tables


def ingest(docset: DocSet) -> list[Document]:
    raise NotImplementedError     # TODO: dispatch on docset.formats[guide_id], parse docset.raw(guide_id)


def chunk(documents: list[Document]) -> list[Chunk]:
    raise NotImplementedError     # TODO: your chunking strategy, chosen by measurement (lesson 8.3)


@dataclass
class Answer:
    text: str
    sources: list[Chunk]
    citations_valid: bool
    grounded: bool


class DocQA:
    def __init__(self, docset: DocSet, llm=None, k: int = 5) -> None:
        raise NotImplementedError     # TODO: ingest, chunk, index

    def ask(self, question: str) -> Answer:
        raise NotImplementedError     # TODO: retrieve, order, prompt, generate, verify citations, check groundedness


def evaluate(qa: DocQA, questions) -> dict:
    raise NotImplementedError     # TODO: retrieval recall, faithfulness, citation validity, correctness by kind


if __name__ == "__main__":
    # TODO: split the questions into dev and test, tune on dev, report every metric on test against the thresholds
    # in the brief, with a confidence interval, and exit non-zero if a threshold is missed.
    raise NotImplementedError
