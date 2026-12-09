"""Shared types and the small provider interfaces the pipeline depends on.

The pipeline only talks to these Protocols, so every external service (Cohere,
Groq, Qdrant) can be swapped - or faked in tests - without touching RAG logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class UpstreamError(Exception):
    """A third-party provider failed (after retries)."""

    def __init__(self, provider: str, message: str, status: int | None = None):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.detail = message
        self.status = status


class ConfigError(Exception):
    """Required configuration (API keys etc.) is missing."""


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    tokens: int


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int


@dataclass
class Point:
    id: str
    vector: list[float]
    payload: dict[str, Any]


@dataclass
class Hit:
    id: str
    score: float
    vector: list[float]
    payload: dict[str, Any] = field(default_factory=dict)


class Embedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> EmbedResult: ...
    async def embed_query(self, text: str) -> EmbedResult: ...


class Reranker(Protocol):
    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """Return [(index_into_documents, relevance_score)], best first."""
        ...


class LLM(Protocol):
    async def complete(self, system: str, user: str) -> LLMResult: ...


class VectorStore(Protocol):
    async def ensure_ready(self) -> None: ...
    async def upsert(self, points: list[Point]) -> None: ...
    async def delete_stale(self, doc_id: str, keep_below_position: int) -> None: ...
    async def delete_doc(self, doc_id: str) -> None: ...
    async def search(self, vector: list[float], limit: int, source: str | None = None) -> list[Hit]: ...
    async def list_docs(self) -> list[dict[str, Any]]: ...
    async def close(self) -> None: ...
