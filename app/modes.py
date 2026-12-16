"""Mode resolution shared by the server, the CLI and the eval harness.

Two independent axes:

* ``retrieval``  — ``bm25`` (default, in-memory, zero deps) or ``pgvector`` (embed chunks,
  store in Postgres + pgvector, hybrid-rank vector + BM25).
* ``answerer``   — ``extractive`` (default, no model call), ``openai`` or ``anthropic``.

Resolution never silently downgrades: a mode that cannot run raises with a message that
says exactly what is missing and how to fix it.
"""

from __future__ import annotations

import os
import socket
import urllib.parse
from dataclasses import dataclass
from typing import Optional

from .embeddings import EmbeddingUnavailable, Embedder, make_embedder
from .llm import provider_available, provider_missing_reason
from .vector_store import VectorStore, VectorStoreUnavailable, make_vector_store

RETRIEVAL_MODES = ("bm25", "pgvector")
ANSWERER_MODES = ("extractive", "openai", "anthropic")
EMBEDDER_MODES = ("local", "openai")

DEFAULT_PG_DSN = "postgresql://rag:rag@127.0.0.1:5433/rag"
DEFAULT_EMBED_DIMENSIONS = 256  # must match LocalHashEmbedder's default


class ModeUnavailable(RuntimeError):
    """A requested mode cannot run here. The message is the fix."""


@dataclass(frozen=True)
class ModeConfig:
    retrieval: str = "bm25"
    answerer: str = "extractive"
    embedder: str = "local"
    pg_dsn: str = ""
    store_kind: str = "pgvector"  # pgvector | memory (same interface, no server)

    @property
    def label(self) -> str:
        return f"{self.retrieval}+{self.answerer}"


def parse_modes(retrieval: str, answerer: str, embedder: str = "local") -> ModeConfig:
    """Validate the three names; raise ValueError with the allowed set on a typo."""
    if retrieval not in RETRIEVAL_MODES:
        raise ValueError(f"unknown retrieval mode {retrieval!r}; expected one of {RETRIEVAL_MODES}")
    if answerer not in ANSWERER_MODES:
        raise ValueError(f"unknown answerer {answerer!r}; expected one of {ANSWERER_MODES}")
    if embedder not in EMBEDDER_MODES:
        raise ValueError(f"unknown embedder {embedder!r}; expected one of {EMBEDDER_MODES}")
    if retrieval == "bm25" and embedder != "local":
        # Not wrong, just pointless: nothing would be embedded. Keep it quiet rather than
        # erroring so a shell alias with --embedder set does not break the default path.
        embedder = "local"
    store_kind = os.environ.get("RAG_VECTOR_STORE", "pgvector").strip().lower() or "pgvector"
    if store_kind not in ("pgvector", "memory"):
        raise ValueError(f"RAG_VECTOR_STORE={store_kind!r}; expected 'pgvector' or 'memory'")
    return ModeConfig(
        retrieval=retrieval,
        answerer=answerer,
        embedder=embedder,
        pg_dsn=os.environ.get("RAG_PG_DSN", DEFAULT_PG_DSN).strip(),
        store_kind=store_kind,
    )


def embedder_for(config: ModeConfig) -> Embedder:
    try:
        return make_embedder(config.embedder)
    except EmbeddingUnavailable as exc:
        raise ModeUnavailable(str(exc)) from exc


def vector_store_for(config: ModeConfig) -> VectorStore:
    try:
        return make_vector_store(
            config.store_kind, DEFAULT_EMBED_DIMENSIONS, dsn=config.pg_dsn
        )
    except VectorStoreUnavailable as exc:
        raise ModeUnavailable(str(exc)) from exc


def answerer_available(answerer: str) -> bool:
    return answerer == "extractive" or provider_available(answerer)


def skip_reason(
    retrieval: str, answerer: str, embedder: str = "local", store_kind: Optional[str] = None
) -> str:
    """Why a mode combination cannot run here; empty string when it can.

    The eval harness calls this so unavailable combinations are *skipped* with a reason
    recorded in the artifact, never counted as failures. ``store_kind`` defaults to
    ``RAG_VECTOR_STORE`` (``pgvector``); pass ``"memory"`` when the caller supplies its own
    in-process store and Postgres reachability should not matter.
    """
    if answerer != "extractive" and not answerer_available(answerer):
        return provider_missing_reason(answerer)
    if retrieval == "pgvector":
        if embedder == "openai" and not os.environ.get("OPENAI_API_KEY", "").strip():
            return "OPENAI_API_KEY is not set; cannot use the OpenAI embedder"
        if store_kind is None:
            store_kind = os.environ.get("RAG_VECTOR_STORE", "pgvector").strip().lower() or "pgvector"
        if store_kind == "memory":
            return ""  # the in-process store needs no server
        dsn = os.environ.get("RAG_PG_DSN", DEFAULT_PG_DSN)
        if not _tcp_open(_host_port_from_dsn(dsn)):
            return (
                f"Postgres is not reachable at {dsn}. Start it with `make pgvector-demo` "
                "or set RAG_PG_DSN."
            )
    return ""


def _host_port_from_dsn(dsn: str) -> tuple:
    parsed = urllib.parse.urlparse(dsn)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    return (host, port)


def _tcp_open(address: tuple, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection(address, timeout=timeout):
            return True
    except OSError:
        return False
