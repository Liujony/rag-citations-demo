from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.version import __version__

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "citations-field-guide.pdf"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def _upload(client: TestClient, path: Path = SAMPLE) -> dict:
    with path.open("rb") as handle:
        response = client.post(
            "/api/documents",
            files={"file": (path.name, handle, "application/pdf")},
        )
    assert response.status_code == 201, response.text
    return response.json()


def test_health_reports_mode(client: TestClient):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["mode"] in {"extractive", "llm"}


def test_health_reports_version_and_uptime(client: TestClient):
    body = client.get("/api/health").json()
    assert body["version"] == __version__
    assert isinstance(body["uptime_s"], (int, float))
    assert body["uptime_s"] >= 0


def test_eval_endpoint_returns_the_artifact(client: TestClient):
    response = client.get("/api/eval")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["questions"] == 10
    assert len(body["rows"]) == 10
    assert body["page_hit_at_3"] == "9/10"
    assert body["cited_page_hit"] == "9/10"
    row = body["rows"][0]
    assert {
        "question",
        "expected",
        "retrieved",
        "cited",
        "page_hit_at_3",
        "cited_page_hit",
    } <= row.keys()


def test_eval_missing_artifact_is_a_json_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import app.main as main

    monkeypatch.setattr(main, "EVAL_RESULTS", tmp_path / "missing.json")
    response = client.get("/api/eval")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert "make eval" in response.json()["detail"]


def test_upload_indexes_pages_and_chunks(client: TestClient):
    body = _upload(client)
    assert body["pages"] == 5
    assert body["pages_with_text"] == 5
    assert body["chunks"] >= 10


def test_ask_returns_citations_on_real_pages(client: TestClient):
    document = _upload(client)
    response = client.post(
        "/api/ask",
        json={"document_id": document["document_id"], "question": "What BM25 parameters are used?"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["supported"] is True
    assert body["citations"], "a supported answer must carry at least one citation"
    assert 1 <= body["citations"][0]["page"] <= 5
    assert "[p." in body["answer"]
    assert body["mode"] == "extractive"


def test_out_of_scope_question_is_not_supported(client: TestClient):
    document = _upload(client)
    response = client.post(
        "/api/ask",
        json={"document_id": document["document_id"], "question": "What is the capital of France?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["supported"] is False
    assert body["citations"] == []


def test_non_pdf_upload_is_rejected(client: TestClient):
    response = client.post(
        "/api/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_ask_unknown_document_is_404(client: TestClient):
    response = client.post(
        "/api/ask", json={"document_id": "does-not-exist", "question": "Anything?"}
    )
    assert response.status_code == 404
