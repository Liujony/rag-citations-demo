"""Application configuration, read once at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Everything tunable, with an explicit default for every value."""

    max_upload_mb: int = 20
    max_pages: int = 200
    chunk_sentences: int = 3
    chunk_overlap: int = 1
    top_k: int = 4
    min_score: float = 0.08
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_s: float = 20.0
    # Mode axes. Defaults keep the zero-dependency path exactly as documented.
    retrieval: str = "bm25"      # bm25 | pgvector
    answerer: str = "extractive"  # extractive | openai | anthropic
    embedder: str = "local"      # local | openai (only meaningful for pgvector)
    pg_dsn: str = ""
    # What backs pgvector mode: the real Postgres store, or an in-process exact-cosine fake
    # with the same interface (offline tests and the "pgvector-local-embed" eval run).
    vector_store: str = "pgvector"  # pgvector | memory

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)

    @property
    def pgvector_enabled(self) -> bool:
        return self.retrieval == "pgvector"


def _choice(name: str, default: str, allowed: tuple) -> str:
    raw = os.environ.get(name, default).strip().lower() or default
    if raw not in allowed:
        raise ValueError(f"{name}={raw!r} is not one of {allowed}")
    return raw


def load_settings() -> Settings:
    return Settings(
        max_upload_mb=_int("RAG_MAX_UPLOAD_MB", 20),
        max_pages=_int("RAG_MAX_PAGES", 200),
        chunk_sentences=_int("RAG_CHUNK_SENTENCES", 3),
        chunk_overlap=_int("RAG_CHUNK_OVERLAP", 1),
        top_k=_int("RAG_TOP_K", 4),
        min_score=_float("RAG_MIN_SCORE", 0.08),
        llm_base_url=os.environ.get("RAG_LLM_BASE_URL", "").strip(),
        llm_api_key=os.environ.get("RAG_LLM_API_KEY", "").strip(),
        llm_model=os.environ.get("RAG_LLM_MODEL", "").strip(),
        llm_timeout_s=_float("RAG_LLM_TIMEOUT_S", 20.0),
        retrieval=_choice("RAG_RETRIEVAL", "bm25", ("bm25", "pgvector")),
        answerer=_choice("RAG_ANSWERER", "extractive", ("extractive", "openai", "anthropic")),
        embedder=_choice("RAG_EMBEDDER", "local", ("local", "openai")),
        pg_dsn=os.environ.get("RAG_PG_DSN", "").strip(),
        vector_store=_choice("RAG_VECTOR_STORE", "pgvector", ("pgvector", "memory")),
    )
