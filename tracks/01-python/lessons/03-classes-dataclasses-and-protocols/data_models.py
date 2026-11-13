"""Lesson 1.3: dataclasses, abstract base classes, protocols and Pydantic models."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator


# --- Dataclasses: plain data you construct yourself -------------------------------

@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)  # a fresh dict per instance

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("id must not be empty")


@dataclass(order=True)
class ScoredDocument:
    """Sorts by score only, so sorted(results, reverse=True) ranks them."""
    score: float
    document: Document = field(compare=False)


# --- Abstract base class: shared code plus a required method ----------------------

class Chunker(ABC):
    @abstractmethod
    def split(self, text: str) -> list[str]:
        """Return the pieces of text."""

    def chunk_document(self, document: Document) -> list[Document]:
        """Shared behaviour every subclass inherits."""
        return [
            Document(f"{document.id}#{i}", piece, dict(document.metadata))
            for i, piece in enumerate(self.split(document.text))
        ]


class SentenceChunker(Chunker):
    def split(self, text: str) -> list[str]:
        return [s.strip() + "." for s in text.split(".") if s.strip()]


# --- Protocol: an interface satisfied by shape, not by inheritance ----------------

@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredDocument]: ...


class KeywordRetriever:
    """Scores documents by how many query words they contain.

    Note that it does not inherit from Retriever. It satisfies the protocol
    because it has a retrieve method with the right signature.
    """

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def retrieve(self, query: str, k: int) -> list[ScoredDocument]:
        words = set(query.lower().split())
        scored = [
            ScoredDocument(float(len(words & set(d.text.lower().split()))), d)
            for d in self.documents
        ]
        return sorted((s for s in scored if s.score > 0), reverse=True)[:k]


def answer_context(retriever: Retriever, query: str, k: int = 2) -> str:
    """Depends only on the protocol, so any retriever works, including a test fake."""
    return "\n".join(s.document.text for s in retriever.retrieve(query, k))


# --- Pydantic: data that arrives from outside and cannot be trusted ---------------

class LineItem(BaseModel):
    description: str
    amount: float = Field(gt=0)


class Invoice(BaseModel):
    vendor: str
    currency: Literal["USD", "EUR", "INR"]
    total: float = Field(gt=0)
    line_items: list[LineItem] = Field(min_length=1)

    @field_validator("vendor")
    @classmethod
    def vendor_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("vendor must not be blank")
        return value

    @model_validator(mode="after")
    def total_matches_items(self) -> Invoice:
        items_total = sum(item.amount for item in self.line_items)
        if abs(items_total - self.total) > 0.01:
            raise ValueError(f"total {self.total} does not match line items {items_total}")
        return self


def parse_invoice(json_text: str) -> Invoice:
    """Parse and validate JSON produced by a model. Raises ValueError with the reasons."""
    try:
        return Invoice.model_validate_json(json_text)
    except ValidationError as e:
        reasons = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'invoice'}: {err['msg']}"
            for err in e.errors())
        raise ValueError(reasons) from e
