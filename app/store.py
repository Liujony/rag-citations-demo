"""In-memory document store. One process, one upload at a time, no database.

The document registry lives in memory in every mode. In ``pgvector`` mode each document
also carries a :class:`~app.hybrid.HybridRetriever` whose embeddings live in Postgres.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Dict, List, Optional

from .chunking import Chunk
from .retrieval import BM25Index

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .hybrid import HybridRetriever


@dataclass
class Document:
    document_id: str
    filename: str
    size_bytes: int
    pages_total: int
    pages_with_text: int
    chunks: List[Chunk]
    index: BM25Index
    hybrid: Optional["HybridRetriever"] = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def summary(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "pages": self.pages_total,
            "pages_with_text": self.pages_with_text,
            "chunks": len(self.chunks),
            "created_at": self.created_at,
        }


class DocumentStore:
    def __init__(self) -> None:
        self._documents: Dict[str, Document] = {}
        self._lock = threading.Lock()

    def add(self, document: Document) -> Document:
        with self._lock:
            self._documents[document.document_id] = document
        return document

    def new_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def get(self, document_id: str) -> Optional[Document]:
        with self._lock:
            return self._documents.get(document_id)

    def delete(self, document_id: str) -> bool:
        with self._lock:
            return self._documents.pop(document_id, None) is not None

    def list(self) -> List[dict]:
        with self._lock:
            return [doc.summary() for doc in self._documents.values()]

    def clear(self) -> None:
        with self._lock:
            self._documents.clear()
