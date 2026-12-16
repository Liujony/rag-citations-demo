"""Request and response models."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    document_id: str = Field(..., min_length=1, max_length=64)
    question: str = Field(..., min_length=2, max_length=600)
    top_k: Optional[int] = Field(default=None, ge=1, le=10)


class Citation(BaseModel):
    page: int
    chunk_id: str
    snippet: str
    score: float


class RetrievedChunk(BaseModel):
    chunk_id: str
    page: int
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    mode: str
    supported: bool
    citations: List[Citation]
    retrieved: List[RetrievedChunk]
    latency_ms: float
    invalid_citations: List[int] = []
    retrieval: str = "bm25"
    fallback_reason: Optional[str] = None


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    size_bytes: int
    pages: int
    pages_with_text: int
    chunks: int
    created_at: str
