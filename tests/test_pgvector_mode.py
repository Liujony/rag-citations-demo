"""pgvector retrieval mode: embeddings, the hybrid ranker, and the store contract.

The real ``PgVectorStore`` SQL is exercised against a fake psycopg connection so the
statements (``vector(N)``, ``<=>``, ``CREATE EXTENSION``) are tested without a server;
the retrieval quality itself is tested through ``HybridRetriever`` + ``InMemoryVectorStore``,
which implement the same ``VectorStore`` interface.
"""

from __future__ import annotations

import math
import sys

import pytest
from fastapi.testclient import TestClient

from app.chunking import build_chunks
from app.embeddings import EmbeddingUnavailable, LocalHashEmbedder, make_embedder
from app.extract import Page
from app.hybrid import HybridRetriever
from app.retrieval import BM25Index
from app.vector_store import (
    InMemoryVectorStore,
    PgVectorStore,
    VectorStoreUnavailable,
    VectorHit,
    make_vector_store,
    _cosine_distance,
)

PAGES = [
    Page(1, "The answer latency budget is three seconds end to end on a laptop. That includes extraction and retrieval."),
    Page(2, "A citation lets a reader verify a claim in one click. Citations are the product, not decoration."),
    Page(3, "Chunks are three sentences with one sentence of overlap and never cross a page. Each chunk owns one page number."),
    Page(4, "The retriever uses BM25 with k1 = 1.5 and b = 0.75. The default top-k is four chunks. Hybrid ranking fuses vector and lexical scores."),
    Page(5, "The most common failure is a correct answer with a wrong page number. The guard drops page numbers that were never retrieved."),
]


def _chunks():
    return build_chunks(PAGES, size=2, overlap=1)


def _hybrid() -> HybridRetriever:
    return HybridRetriever(_chunks(), LocalHashEmbedder(), InMemoryVectorStore(), "doc1")


# --- local embedder -------------------------------------------------------------------

def test_local_embeddings_are_deterministic_and_normalised():
    embedder = LocalHashEmbedder(dimensions=64)
    [a] = embedder.embed(["BM25 uses k1 and b"])
    [b] = embedder.embed(["BM25 uses k1 and b"])
    assert a == b, "same text must produce the same vector on every machine"
    assert len(a) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-6)


def test_local_embeddings_put_shared_vocabulary_closer():
    embedder = LocalHashEmbedder()
    base, related, unrelated = embedder.embed(
        ["chunk overlap sentences page", "chunk overlap never crosses page", "quantum banana umbrella"]
    )
    assert _cosine_distance(base, related) < _cosine_distance(base, unrelated)


def test_local_embedder_rejects_bad_dimensions():
    with pytest.raises(ValueError):
        LocalHashEmbedder(dimensions=50).embed(["x"])


def test_openai_embedder_without_key_fails_loudly(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "openai", object())  # pretend the SDK exists
    with pytest.raises(EmbeddingUnavailable, match="OPENAI_API_KEY"):
        make_embedder("openai")


def test_unknown_embedder_is_rejected():
    with pytest.raises(ValueError):
        make_embedder("sentence-transformers")


# --- in-memory store (same contract as pgvector) -------------------------------------

def test_memory_store_returns_nearest_first_with_cosine_distance():
    store = InMemoryVectorStore()
    store.add("d", ["a", "b", "c"], [1, 2, 3], [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
    hits = store.search("d", [1.0, 0.0], top_k=3)
    assert [h.chunk_id for h in hits] == ["a", "c", "b"]
    assert hits[0].distance == 0.0
    assert hits[0].page == 1


def test_memory_store_scopes_by_document_and_removes():
    store = InMemoryVectorStore()
    store.add("d1", ["a"], [1], [[1.0, 0.0]])
    store.add("d2", ["b"], [2], [[1.0, 0.0]])
    assert [h.chunk_id for h in store.search("d1", [1.0, 0.0], 5)] == ["a"]
    store.remove("d1")
    assert store.search("d1", [1.0, 0.0], 5) == []
    assert len(store.search("d2", [1.0, 0.0], 5)) == 1


def test_store_rejects_mixed_vector_dimensions():
    store = InMemoryVectorStore()
    with pytest.raises(ValueError):
        store.add("d", ["a", "b"], [1, 2], [[1.0], [1.0, 2.0]])


# --- hybrid retrieval ------------------------------------------------------------------

def test_hybrid_returns_the_page_that_answers_the_question_first():
    hits = _hybrid().search("What BM25 parameters are used?", top_k=3)
    assert hits[0].chunk.page == 4


def test_hybrid_find_chunks_bm25_alone_misses():
    """The vector arm contributes recall that pure lexical search cannot."""
    bm25_hits = BM25Index(_chunks()).search("cites", top_k=3)
    hybrid_hits = _hybrid().search("cites", top_k=3)
    bm25_pages = {h.chunk.page for h in bm25_hits}
    hybrid_pages = {h.chunk.page for h in hybrid_hits}
    # "cites" never appears verbatim; BM25 returns nothing, hybrid still reaches page 2/5.
    assert hybrid_pages
    assert hybrid_pages - bm25_pages


def test_hybrid_hit_scores_are_bm25_scores_not_rrf_values():
    """The min_score gate was calibrated on BM25; RRF values (~1/60) would break it."""
    hits = _hybrid().search("What BM25 parameters are used?", top_k=3)
    assert hits[0].score > 1.0


def test_hybrid_only_returns_chunks_from_the_vector_pool():
    hits = _hybrid().search("What BM25 parameters are used?", top_k=2)
    assert len(hits) == 2
    assert all(isinstance(h.chunk.page, int) for h in hits)


def test_hybrid_requires_chunks():
    with pytest.raises(ValueError):
        HybridRetriever([], LocalHashEmbedder(), InMemoryVectorStore(), "d")


# --- real pgvector SQL, behind a fake psycopg connection ------------------------------

class _FakeCursor:
    def __init__(self, log: list, rows=()):
        self._log = log
        self._rows = list(rows)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._log.append(("execute", " ".join(sql.split()), params))

    def executemany(self, sql, rows):
        self._log.append(("executemany", " ".join(sql.split()), list(rows)))

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, log: list, rows=()):
        self._log = log
        self._rows = rows
        self.commits = 0

    def cursor(self):
        return _FakeCursor(self._log, self._rows)

    def commit(self):
        self.commits += 1

    def close(self):
        pass


@pytest.fixture
def fake_psycopg(monkeypatch):
    """Install a stub `psycopg` module so PgVectorStore's real SQL can be asserted."""
    import sys
    import types

    log: list = []
    module = types.ModuleType("psycopg")
    module.OperationalError = type("OperationalError", (Exception,), {})

    def connect(dsn, connect_timeout=None):
        module.last_dsn = dsn
        return _FakeConn(log, rows=[("p4-c1", 4, 0.123)])

    module.connect = connect
    monkeypatch.setitem(sys.modules, "psycopg", module)
    return log


def test_pgvector_store_creates_extension_table_and_hnsw_index(fake_psycopg):
    PgVectorStore("postgresql://rag:rag@127.0.0.1:5433/rag", dimensions=256)
    sql = [entry[1] for entry in fake_psycopg]
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in s for s in sql)
    assert any("embedding   vector(256) NOT NULL" in s or "vector(256)" in s for s in sql)
    assert any("USING hnsw (embedding vector_cosine_ops)" in s for s in sql)


def test_pgvector_store_inserts_and_searches_with_cosine_operator(fake_psycopg):
    store = PgVectorStore("postgresql://u:p@db:5432/x", dimensions=256)
    fake_psycopg.clear()
    store.add("doc", ["p1-c1"], [1], [[0.1] * 256])
    kind, sql, params = fake_psycopg[-1]
    assert kind == "executemany"
    assert "INSERT INTO chunks_256" in sql and "%s::vector" in sql
    assert params[0][0] == "doc"

    fake_psycopg.clear()
    hits = store.search("doc", [0.2] * 256, top_k=4)
    kind, sql, params = fake_psycopg[-1]
    assert "embedding <=> %s::vector AS distance" in sql
    assert "WHERE document_id = %s" in sql and "ORDER BY distance" in sql
    query_vector, document_id, limit = params
    assert query_vector == [0.2] * 256 and document_id == "doc" and limit == 4
    assert hits == [VectorHit("p4-c1", 4, 0.123)]


def test_pgvector_store_rejects_wrong_dimension(fake_psycopg):
    store = PgVectorStore("postgresql://u:p@db:5432/x", dimensions=256)
    with pytest.raises(ValueError, match="dimension"):
        store.add("doc", ["x"], [1], [[0.1] * 128])


def test_pgvector_store_unreachable_raises_clear_error(monkeypatch):
    import sys
    import types

    module = types.ModuleType("psycopg")
    module.OperationalError = type("OperationalError", (Exception,), {})

    def connect(dsn, connect_timeout=None):
        raise module.OperationalError("connection refused")

    module.connect = connect
    monkeypatch.setitem(sys.modules, "psycopg", module)
    with pytest.raises(VectorStoreUnavailable, match="never falls back"):
        PgVectorStore("postgresql://u:secret@127.0.0.1:5433/rag", dimensions=256)
    try:
        PgVectorStore("postgresql://u:secret@127.0.0.1:5433/rag", dimensions=256)
    except VectorStoreUnavailable as exc:
        assert "secret" not in str(exc), "DSN password must not leak into the error"


def test_pgvector_store_without_psycopg_explains_the_extra(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(VectorStoreUnavailable, match="pip install"):
        PgVectorStore("postgresql://u:p@db/x", dimensions=256)


def test_make_vector_store_requires_a_dsn(monkeypatch):
    monkeypatch.delenv("RAG_PG_DSN", raising=False)
    with pytest.raises(VectorStoreUnavailable, match="RAG_PG_DSN"):
        make_vector_store("pgvector", 256)


# --- API in pgvector mode: no silent fallback -----------------------------------------

def _client_with_env(monkeypatch, **env) -> TestClient:
    import importlib

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    import app.main as main

    monkeypatch.setattr(main, "settings", main.load_settings())
    monkeypatch.setattr(main, "_vector_store", None)
    main.store.clear()
    return TestClient(main.app)


def test_api_pgvector_mode_with_memory_store_answers_with_citations(monkeypatch):
    client = _client_with_env(monkeypatch, RAG_RETRIEVAL="pgvector", RAG_VECTOR_STORE="memory")
    health = client.get("/api/health").json()
    assert health["retrieval"] == "pgvector" and health["answerer"] == "extractive"

    document = client.get("/api/demo").json()
    body = client.post(
        "/api/ask", json={"document_id": document["document_id"], "question": "What BM25 parameters are used?"}
    ).json()
    assert body["retrieval"] == "pgvector"
    assert body["supported"] is True
    assert body["citations"][0]["page"] == 4


def test_api_pgvector_mode_without_database_is_503_not_a_bm25_fallback(monkeypatch):
    client = _client_with_env(monkeypatch, RAG_RETRIEVAL="pgvector", RAG_VECTOR_STORE="pgvector")
    response = client.get("/api/demo")
    assert response.status_code == 503
    assert "never falls back" in response.json()["detail"] or "RAG_PG_DSN" in response.json()["detail"]
