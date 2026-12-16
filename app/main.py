"""FastAPI application: upload a PDF, ask a question, get an answer with page citations."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .answer import Answer, extractive_answer, guard_citations, llm_answer
from .chunking import build_chunks
from .config import Settings, load_settings
from .embeddings import EmbeddingUnavailable, make_embedder
from .extract import UnreadablePDF, extract_pages
from .hybrid import HybridRetriever
from .llm import LLMAnswerer, LLMProviderUnavailable
from .modes import ModeUnavailable
from .retrieval import BM25Index, Hit
from .schemas import AskRequest, AskResponse, DocumentResponse
from .store import Document, DocumentStore
from .vector_store import VectorStore, VectorStoreUnavailable, make_vector_store
from .version import __version__

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SAMPLE_PDF = BASE_DIR / "samples" / "citations-field-guide.pdf"
SAMPLE_QUESTION = "What BM25 parameters does the retriever use?"
EVAL_RESULTS = BASE_DIR / "eval-results.json"

settings: Settings = load_settings()
store = DocumentStore()
STARTED_AT = time.monotonic()

# Built lazily on the first document in pgvector mode, so the server can still start and
# report `/api/health` when Postgres is down; uploads then fail with a clear 503.
_vector_store: Optional[VectorStore] = None
_answerer: Optional[LLMAnswerer] = None


def _get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        embedder = make_embedder(settings.embedder)
        _vector_store = make_vector_store(
            settings.vector_store, embedder.dimensions, dsn=settings.pg_dsn
        )
    return _vector_store


def _get_answerer() -> Optional[LLMAnswerer]:
    """The SDK answerer, or None in extractive mode. Raises if it cannot be built."""
    global _answerer
    if settings.answerer == "extractive":
        return None
    if _answerer is None:
        _answerer = LLMAnswerer(settings.answerer)
    return _answerer


app = FastAPI(
    title="RAG citations demo",
    description="Upload a PDF, ask a question, get an answer with page-level citations.",
    version=__version__,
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
    document_id = store.new_id()
    hybrid = None
    if settings.pgvector_enabled:
        embedder = make_embedder(settings.embedder)
        hybrid = HybridRetriever(chunks, embedder, _get_vector_store(), document_id)
    return Document(
        document_id=document_id,
        filename=filename,
        size_bytes=len(data),
        pages_total=total,
        pages_with_text=len(pages),
        chunks=chunks,
        index=BM25Index(chunks),
        hybrid=hybrid,
    )


def _retrieve(document: Document, question: str, top_k: int) -> List[Hit]:
    """Query whichever index the document was built with."""
    if document.hybrid is not None:
        return document.hybrid.search(question, top_k=top_k)
    return document.index.search(question, top_k=top_k)


def _compose(question: str, hits: List[Hit], settings: Settings) -> Answer:
    """Answer with the configured answerer; citations are validated in every mode.

    Priority: ``--answerer openai|anthropic`` (SDK) → legacy ``RAG_LLM_*`` OpenAI-compatible
    endpoint → extractive. Any model path that yields nothing usable (NOT_FOUND, no surviving
    citation, transport error) falls back to the extractive answer, and ``Answer.error``
    records why so the API can surface it.
    """
    fallback_reason = ""

    if settings.answerer != "extractive":
        try:
            answerer = _get_answerer()
        except LLMProviderUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        try:
            result = answerer.answer(question, hits)
        except Exception as exc:  # SDK transport / API errors: do not leak them to the client
            result = None
            fallback_reason = f"{settings.answerer} call failed: {type(exc).__name__}"
        if result is not None:
            citations: List[dict] = []
            for page in result.cited_pages:
                hit = next((h for h in hits if h.chunk.page == page), None)
                if hit is None:
                    continue
                citations.append(
                    {
                        "page": page,
                        "chunk_id": hit.chunk.chunk_id,
                        "snippet": hit.chunk.sentences[0] if hit.chunk.sentences else hit.chunk.text,
                        "score": hit.score,
                    }
                )
            return Answer(
                text=result.text,
                mode=settings.answerer,
                citations=citations,
                supported=True,
                invalid=list(result.invalid_pages),
            )
        if not fallback_reason:
            fallback_reason = f"{settings.answerer} returned no usable citation"

    elif settings.llm_enabled:
        answer = llm_answer(settings, question, hits)
        if answer is not None:
            return answer
        fallback_reason = "llm returned no usable citation"

    answer = extractive_answer(question, hits, min_score=settings.min_score)
    answer.error = fallback_reason
    return answer


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "uptime_s": round(time.monotonic() - STARTED_AT, 1),
        "mode": "llm" if settings.llm_enabled else "extractive",
        "retrieval": settings.retrieval,
        "answerer": settings.answerer,
        "documents": len(store.list()),
    }


@app.get("/api/eval")
def eval_results() -> dict:
    """Return the checked-in eval artifact so the UI can show the same numbers.

    The file is produced by `make eval`; absence is a 404, not an empty 200, so a
    caller can tell "never measured" from "measured zero".
    """
    if not EVAL_RESULTS.exists():
        raise HTTPException(
            status_code=404,
            detail="eval-results.json not found. Run `make eval` to generate it.",
        )
    try:
        payload = json.loads(EVAL_RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500, detail="eval-results.json could not be read."
        ) from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=500, detail="eval-results.json is not an object.")
    return payload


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
    except (VectorStoreUnavailable, ModeUnavailable, EmbeddingUnavailable) as exc:
        # pgvector mode with Postgres down: say so, do not fall back to BM25.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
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
    try:
        document = _index_document(SAMPLE_PDF.name, SAMPLE_PDF.read_bytes(), settings)
    except (VectorStoreUnavailable, ModeUnavailable, EmbeddingUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    store.add(document)
    return document.summary()


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: str) -> None:
    document = store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if document.hybrid is not None:
        document.hybrid.store.remove(document_id)
    store.delete(document_id)


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest) -> dict:
    document = store.get(request.document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found. Upload it first.")

    started = time.perf_counter()
    top_k = request.top_k or settings.top_k
    hits = _retrieve(document, request.question, top_k)

    answer = _compose(request.question, hits, settings)

    # Belt and braces: whatever produced the text, only retrieved pages survive.
    guarded, _used, invalid = guard_citations(
        answer.text, [chunk.page for chunk in document.chunks]
    )
    answer.text = guarded
    answer.citations = [c for c in answer.citations if c["page"] in {h.chunk.page for h in hits}]
    invalid = sorted(set(invalid) | set(answer.invalid))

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
        "retrieval": settings.retrieval,
        "fallback_reason": answer.error or None,
    }


@app.get("/api/sample-question", include_in_schema=False)
def sample_question() -> dict:
    return {"question": SAMPLE_QUESTION}


def main() -> None:  # pragma: no cover - entrypoint for `python -m app.main`
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":  # pragma: no cover
    main()
