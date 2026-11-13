"""Solutions to the coding exercises for lesson 1.3."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, Field, field_validator


# Exercise 1 -------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def not_only_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=1024, gt=0, le=128_000)

    @field_validator("messages")
    @classmethod
    def starts_with_user(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        if value[0].role != "user":
            raise ValueError("the first message must be from the user")
        return value


# Exercise 2 -------------------------------------------------------------------------

class VectorStore(Protocol):
    def add(self, id: str, vector: list[float]) -> None: ...
    def search(self, vector: list[float], k: int) -> list[str]: ...


class InMemoryVectorStore:
    """Satisfies VectorStore without inheriting from it."""

    def __init__(self) -> None:
        self._vectors: dict[str, list[float]] = {}

    def add(self, id: str, vector: list[float]) -> None:
        self._vectors[id] = vector

    def search(self, vector: list[float], k: int) -> list[str]:
        def cosine(other: list[float]) -> float:
            dot = sum(a * b for a, b in zip(vector, other))
            norms = math.hypot(*vector) * math.hypot(*other)
            return dot / norms if norms else 0.0

        ranked = sorted(self._vectors, key=lambda id: cosine(self._vectors[id]), reverse=True)
        return ranked[:k]


# Exercise 3 -------------------------------------------------------------------------

@dataclass(frozen=True, order=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.input_tokens + other.input_tokens,
                     self.output_tokens + other.output_tokens)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens
