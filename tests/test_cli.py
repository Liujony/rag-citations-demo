"""CLI argument parsing and mode resolution for `python -m app.cli`."""

from __future__ import annotations

import os
import sys

import pytest

from app import cli
from app.modes import parse_modes, skip_reason


# --- argparse -------------------------------------------------------------------------

def test_defaults_are_the_documented_zero_dependency_path():
    args = cli.build_parser().parse_args([])
    assert (args.retrieval, args.answerer, args.embedder) == ("bm25", "extractive", "local")
    assert (args.host, args.port, args.reload) == ("127.0.0.1", 8000, False)


def test_each_flag_accepts_its_documented_choices():
    parser = cli.build_parser()
    args = parser.parse_args(["--retrieval", "pgvector", "--answerer", "anthropic"])
    assert args.retrieval == "pgvector" and args.answerer == "anthropic"
    args = parser.parse_args(["--retrieval", "bm25", "--answerer", "openai", "--embedder", "openai"])
    assert args.embedder == "openai"


@pytest.mark.parametrize("flag,value", [("--retrieval", "faiss"), ("--answerer", "gemini"), ("--embedder", "bert")])
def test_unknown_mode_is_a_usage_error_not_a_silent_default(flag, value, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args([flag, value])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_port_and_host_are_parsed():
    args = cli.build_parser().parse_args(["--port", "9000", "--host", "0.0.0.0", "--reload"])
    assert args.port == 9000 and args.host == "0.0.0.0" and args.reload is True


# --- parse_modes / skip_reason ----------------------------------------------------------

def test_parse_modes_round_trips():
    config = parse_modes("pgvector", "openai", "openai")
    assert config.label == "pgvector+openai"
    assert config.embedder == "openai"


def test_parse_modes_rejects_typos_with_the_allowed_set():
    with pytest.raises(ValueError, match="bm25"):
        parse_modes("vector", "extractive")
    with pytest.raises(ValueError, match="anthropic"):
        parse_modes("bm25", "claude")


def test_embedder_is_ignored_for_bm25():
    assert parse_modes("bm25", "extractive", "openai").embedder == "local"


def test_invalid_vector_store_env_is_rejected(monkeypatch):
    monkeypatch.setenv("RAG_VECTOR_STORE", "faiss")
    with pytest.raises(ValueError, match="RAG_VECTOR_STORE"):
        parse_modes("pgvector", "extractive")


def test_skip_reason_explains_a_missing_answerer_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "anthropic", None)
    reason = skip_reason("bm25", "anthropic")
    assert "ANTHROPIC_API_KEY" in reason or "anthropic" in reason


def test_skip_reason_is_empty_for_the_offline_modes(monkeypatch):
    assert skip_reason("bm25", "extractive") == ""
    assert skip_reason("pgvector", "extractive", "local", store_kind="memory") == ""


def test_skip_reason_reports_postgres_down(monkeypatch):
    monkeypatch.setenv("RAG_PG_DSN", "postgresql://u:p@127.0.0.1:1/none")  # nothing listens on port 1
    reason = skip_reason("pgvector", "extractive")
    assert "Postgres is not reachable" in reason and "make pgvector-demo" in reason


def test_skip_reason_reports_missing_openai_key_for_openai_embeddings(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "OPENAI_API_KEY" in skip_reason("pgvector", "extractive", "openai", store_kind="memory")


# --- main(): mode gating before the server starts --------------------------------------

def test_main_refuses_unavailable_pgvector_mode_without_falling_back(monkeypatch, capsys):
    monkeypatch.setenv("RAG_PG_DSN", "postgresql://u:p@127.0.0.1:1/none")
    monkeypatch.delenv("RAG_VECTOR_STORE", raising=False)
    code = cli.main(["--retrieval", "pgvector"])
    assert code == 2
    err = capsys.readouterr().err
    assert "cannot run here" in err and "never falls back" in err
    assert os.environ.get("RAG_RETRIEVAL") != "pgvector", "mode must not be exported on failure"


def test_main_exports_the_mode_and_starts_uvicorn(monkeypatch):
    started = {}

    def fake_run(app_path, host, port, reload):
        started.update(app=app_path, host=host, port=port, reload=reload)

    monkeypatch.setenv("RAG_VECTOR_STORE", "memory")
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", fake_run)
    code = cli.main(["--retrieval", "pgvector", "--port", "8123"])
    assert code == 0
    assert started == {"app": "app.main:app", "host": "127.0.0.1", "port": 8123, "reload": False}
    assert os.environ["RAG_RETRIEVAL"] == "pgvector"
    assert os.environ["RAG_ANSWERER"] == "extractive"
