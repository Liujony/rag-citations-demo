"""Vector store: Postgres + pgvector in production, an exact-cosine fake for offline runs.

Both implementations satisfy :class:`VectorStore`, so the retrieval layer never knows which
one it is talking to. ``PgVectorStore`` keeps the real SQL — ``vector`` column, ``<=>``
distance operator, ``CREATE EXTENSION`` — and imports ``psycopg`` lazily so the default
``bm25`` path needs nothing installed.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

Vector = List[float]


class VectorStoreUnavailable(RuntimeError):
    """Raised when the configured store cannot be reached or configured."""


@dataclass(frozen=True)
class VectorHit:
    chunk_id: str
    page: int
    distance: float  # 0 = identical under cosine distance; lower is better


class VectorStore(Protocol):
    def reset(self) -> None: ...  # pragma: no cover - interface

    def remove(self, document_id: str) -> None: ...  # pragma: no cover - interface

    def add(self, document_id: str, chunk_ids: Sequence[str], pages: Sequence[int],
            vectors: Sequence[Vector]) -> None: ...  # pragma: no cover - interface

    def search(self, document_id: str, query_vector: Vector, top_k: int) -> List[VectorHit]:
        ...  # pragma: no cover - interface


def _check_dimensions(vectors: Sequence[Vector]) -> int:
    if not vectors:
        return 0
    dimensions = len(vectors[0])
    if any(len(vector) != dimensions for vector in vectors):
        raise ValueError("all vectors must share one dimension")
    return dimensions


class InMemoryVectorStore:
    """Exact cosine distance over a dict. Same contract as pgvector, no server."""

    name = "memory"

    def __init__(self) -> None:
        self._rows: Dict[str, List[Tuple[str, int, Vector]]] = {}

    def reset(self) -> None:
        self._rows.clear()

    def remove(self, document_id: str) -> None:
        self._rows.pop(document_id, None)

    def add(self, document_id: str, chunk_ids: Sequence[str], pages: Sequence[int],
            vectors: Sequence[Vector]) -> None:
        _check_dimensions(vectors)
        self._rows[document_id] = list(zip(chunk_ids, pages, vectors))

    def search(self, document_id: str, query_vector: Vector, top_k: int) -> List[VectorHit]:
        hits: List[VectorHit] = []
        for chunk_id, page, vector in self._rows.get(document_id, []):
            hits.append(VectorHit(chunk_id, page, _cosine_distance(query_vector, vector)))
        hits.sort(key=lambda hit: (hit.distance, hit.chunk_id))
        return hits[:top_k]


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if not norm_a or not norm_b:
        return 1.0
    return round(1.0 - dot / (norm_a * norm_b), 6)


class PgVectorStore:
    """Chunks embedded into a ``vector(N)`` column and ranked with ``<=>`` (cosine).

    One table per dimension width keeps the column type honest. The ``pgvector`` extension
    must be available on the server (``pgvector/pgvector:pg16`` in docker-compose.yml).
    """

    name = "pgvector"

    def __init__(self, dsn: str, dimensions: int, connect_timeout_s: float = 3.0):
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VectorStoreUnavailable(
                "the 'psycopg' package is required for --retrieval pgvector. "
                "Install it with: pip install 'rag-citations-demo[pgvector]' or pip install psycopg[binary]"
            ) from exc
        self._psycopg = psycopg
        self.dsn = dsn
        self.dimensions = dimensions
        try:
            self._conn = psycopg.connect(dsn, connect_timeout=int(connect_timeout_s))
        except psycopg.OperationalError as exc:
            raise VectorStoreUnavailable(
                f"Postgres is not reachable at {self._redacted_dsn()}. "
                "Start it with `make pgvector-demo` (docker compose up -d pg) "
                "or set RAG_PG_DSN, then retry. pgvector mode never falls back to BM25."
            ) from exc
        self._ensure_schema()

    def _redacted_dsn(self) -> str:
        # Keep host/port/db, drop any password in the URL.
        if "@" in self.dsn:
            return self.dsn.split("@", 1)[1]
        return self.dsn

    def _ensure_schema(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks_{self.dimensions} (
                    document_id text   NOT NULL,
                    chunk_id    text   NOT NULL,
                    page        int    NOT NULL,
                    embedding   vector({self.dimensions}) NOT NULL,
                    PRIMARY KEY (document_id, chunk_id)
                )
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS chunks_{self.dimensions}_embed_idx
                ON chunks_{self.dimensions} USING hnsw (embedding vector_cosine_ops)
                """
            )
        self._conn.commit()

    def reset(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(f"DELETE FROM chunks_{self.dimensions}")
        self._conn.commit()

    def remove(self, document_id: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(f"DELETE FROM chunks_{self.dimensions} WHERE document_id = %s", (document_id,))
        self._conn.commit()

    def add(self, document_id: str, chunk_ids: Sequence[str], pages: Sequence[int],
            vectors: Sequence[Vector]) -> None:
        dimensions = _check_dimensions(vectors)
        if dimensions != self.dimensions:
            raise ValueError(
                f"embedding dimension {dimensions} does not match store dimension {self.dimensions}"
            )
        rows = list(zip([document_id] * len(chunk_ids), chunk_ids, pages, vectors))
        with self._conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO chunks_{self.dimensions} (document_id, chunk_id, page, embedding)
                VALUES (%s, %s, %s, %s::vector)
                ON CONFLICT (document_id, chunk_id) DO UPDATE
                SET page = EXCLUDED.page, embedding = EXCLUDED.embedding
                """,
                rows,
            )
        self._conn.commit()

    def search(self, document_id: str, query_vector: Vector, top_k: int) -> List[VectorHit]:
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT chunk_id, page, embedding <=> %s::vector AS distance
                FROM chunks_{self.dimensions}
                WHERE document_id = %s
                ORDER BY distance
                LIMIT %s
                """,
                (list(query_vector), document_id, top_k),
            )
            rows = cur.fetchall()
        return [VectorHit(chunk_id, int(page), float(distance)) for chunk_id, page, distance in rows]

    def close(self) -> None:
        self._conn.close()


def make_vector_store(kind: str, dimensions: int, dsn: str = "") -> VectorStore:
    if kind == "memory":
        return InMemoryVectorStore()
    if kind == "pgvector":
        dsn = dsn or os.environ.get("RAG_PG_DSN", "").strip()
        if not dsn:
            raise VectorStoreUnavailable(
                "RAG_PG_DSN is not set. Example: postgresql://rag:rag@127.0.0.1:5433/rag"
            )
        return PgVectorStore(dsn, dimensions)
    raise ValueError(f"unknown vector store: {kind}")
