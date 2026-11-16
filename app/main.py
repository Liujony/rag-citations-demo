"""FastAPI application: upload a PDF, ask a question, get an answer with page citations."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .answer import extractive_answer, guard_citations, llm_answer
from .chunking import build_chunks
from .config import Settings, load_settings
from .extract import UnreadablePDF, extract_pages
from .retrieval import BM25Index
from .schemas import AskRequest, AskResponse, DocumentResponse
from .store import Document, DocumentStore

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SAMPLE_PDF = BASE_DIR / "samples" / "citations-field-guide.pdf"
SAMPLE_QUESTION = "What BM25 parameters does the retriever use?"

settings: Settings = load_settings()
store = DocumentStore()

app = FastAPI(
    title="RAG citations demo",
    description="Upload a PDF, ask a question, get an answer with page-level citations.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _index_document(
    filename: str, data: bytes, settings: Settings
) -> Document:
    pages, total = extract_pages(data, max_pages=settings.max_pages)
    chunks = build_chunks(
        pages,
        size=settings.chunk_sentences,
        overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise UnreadablePDF("the PDF produced no text chunks")
    return Document(
        document_id=store.new_id(),
        filename=filename,
        size_bytes=len(data),
        pages_total=total,
        pages_with_text=len(pages),
        chunks=chunks,
        index=BM25Index(chunks),
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "mode": "llm" if settings.llm_enabled else "extractive",
        "documents": len(store.list()),
    }


@app.get("/api/documents", response_model=List[DocumentResponse])
def list_documents() -> List[dict]:
    return store.list()


@app.post("/api/documents", response_model=DocumentResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)) -> dict:
    name = file.filename or "document.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > limit:
        raise HTTPException(
            status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB."
        )
    try:
        document = _index_document(name, data, settings)
    except UnreadablePDF as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    store.add(document)
    return document.summary()


@app.get("/api/demo", response_model=DocumentResponse)
def load_demo_document() -> dict:
    """Load the bundled sample once, so the UI can show a real answer immediately."""
    for summary in store.list():
        if summary["filename"] == SAMPLE_PDF.name:
            return summary
    if not SAMPLE_PDF.exists():
        raise HTTPException(status_code=404, detail="Sample document is missing.")
    document = _index_document(SAMPLE_PDF.name, SAMPLE_PDF.read_bytes(), settings)
    store.add(document)
    return document.summary()


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: str) -> None:
    if not store.delete(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest) -> dict:
    document = store.get(request.document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found. Upload it first.")

    started = time.perf_counter()
    top_k = request.top_k or settings.top_k
    hits = document.index.search(request.question, top_k=top_k)

    answer = llm_answer(settings, request.question, hits) if settings.llm_enabled else None
    if answer is None:
        answer = extractive_answer(request.question, hits, min_score=settings.min_score)

    # Belt and braces: whatever produced the text, only retrieved pages survive.
    guarded, _used, invalid = guard_citations(
        answer.text, [chunk.page for chunk in document.chunks]
    )
    answer.text = guarded
    answer.citations = [c for c in answer.citations if c["page"] in {h.chunk.page for h in hits}]

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "answer": answer.text,
        "mode": answer.mode,
        "supported": answer.supported and bool(answer.citations),
        "citations": answer.citations,
        "retrieved": [
            {
                "chunk_id": hit.chunk.chunk_id,
                "page": hit.chunk.page,
                "text": hit.chunk.text,
                "score": hit.score,
            }
            for hit in hits
        ],
        "latency_ms": latency_ms,
        "invalid_citations": invalid,
    }


@app.get("/api/sample-question", include_in_schema=False)
def sample_question() -> dict:
    return {"question": SAMPLE_QUESTION}


def main() -> None:  # pragma: no cover - entrypoint for `python -m app.main`
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":  # pragma: no cover
    main()
