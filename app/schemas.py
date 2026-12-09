from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class IngestRequest(BaseModel):
    text: str = Field(..., min_length=20, description="Document text (plain text or markdown)")
    source: str | None = Field(None, max_length=120, description="Name used in citations; re-using a name replaces that document")
    title: str | None = Field(None, max_length=200)

    @field_validator("source", "title")
    @classmethod
    def _clean(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = "".join(ch for ch in v if ch.isprintable()).strip()
        return v or None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    source: str | None = Field(None, max_length=120, description="Optionally restrict to one document")

    @field_validator("question")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("question is too short")
        return v


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    title: str
    chunks: int
    avg_chunk_tokens: int
    timings_ms: dict[str, float]
    usage: dict[str, Any]


class SourceOut(BaseModel):
    index: int
    source: str
    title: str
    section: str
    position: int
    rerank_score: float
    text: str
    snippet: str
    cited: bool


class QueryResponse(BaseModel):
    answer: str
    no_answer: bool
    sources: list[SourceOut]
    timings_ms: dict[str, float]
    usage: dict[str, Any]
    warning: str | None = None
