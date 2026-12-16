# rag-citations-demo

Upload a PDF, ask a question, get an answer where **every sentence carries the page it came
from** — and the retrieved passages stay on screen so the reader can check it.

No API key. No vector database. No build step. The demo runs with `python` and two commands.

![Screenshot](docs/screenshot.png)

## What it does

1. **Ingest** — extract text page by page, repair PDF hyphenation, keep headings out of claims.
2. **Chunk** — three sentences with one sentence of overlap, **never across a page**, so each
   chunk has exactly one page number.
3. **Retrieve** — BM25 (k1 = 1.5, b = 0.75), top 4 chunks, pure Python.
4. **Answer** — extractive by default: pick the sentences that answer the question and append
   `[p.N]`. If `RAG_LLM_BASE_URL` + `RAG_LLM_MODEL` are set, an OpenAI-compatible model writes
   the answer instead.
5. **Guard** — every citation is checked against the retrieved pages. Unknown page numbers are
   dropped, in both modes. This is the part most demos skip.

## Architecture

![Architecture](docs/architecture.png)

```
browser ──► FastAPI ──► ingest (pypdf → chunks) ──► BM25 ──► answer ──► citation guard ──► JSON/UI
                                                              └── LLM (optional)
```

The response is deliberately boring: `{answer, citations[], retrieved[], supported, latency_ms,
invalid_citations[]}`. The UI renders the same data a client would.

## Run it

```bash
make dev            # creates .venv, installs deps, serves http://127.0.0.1:8000
```

Then open <http://127.0.0.1:8000/?demo=1> to load the bundled five-page sample and see a real
answer immediately.

Other commands:

```bash
make test           # 17 pytest tests
make eval           # 10-question citation eval  → eval-results.json
make bench          # 40 end-to-end /api/ask runs → bench-results.json
```

Docker:

```bash
docker build -t rag-citations-demo .
docker run --rm -p 8000:8000 rag-citations-demo
```

## Measured, not asserted

| Metric | Value | How to reproduce |
|---|---|---|
| Citation page hits | **9 / 10** | `make eval` (10 questions, 5-page PDF) |
| Latency, p50 / p95 | **4.25 ms / 5.35 ms** | `make bench` (40 runs, local, extractive) |
| Keys required to run | **0** | `make dev` with an empty environment |

The single miss is a lexical gap, not a hidden fix: the question says "cites", the document says
"citation", and BM25 only sees tokens. It is left in `eval-results.json` on purpose. An honest
9/10 is more useful than a curated 10/10.

![Metrics](docs/metrics.png)

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/documents` | Upload a PDF (multipart, ≤20 MB) → `{document_id, pages, chunks}` |
| `POST` | `/api/ask` | `{document_id, question}` → answer + citations + retrieved chunks |
| `GET` | `/api/demo` | Load the bundled sample once |
| `GET` | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents/{id}` | Drop a document |
| `GET` | `/api/health` | `{status, mode, documents}` |

Interactive docs at `/docs`.

## Design notes

- **Page-scoped chunks** are the whole trick. A chunk that spans pages 3–4 can only cite one of
  them, which is how demos end up with confidently wrong page numbers.
- **Headings are not claims.** Short lines without terminal punctuation are split off before
  chunking, so an answer never opens with a section title.
- **The guard is mode-independent.** LLM output is parsed for `[p.N]` and checked against the
  retrieved pages; if nothing survives, the request falls back to the extractive answer.
- **In-memory store.** One process, no persistence — this is a demo of the citation path, not a
  document platform. Swap `DocumentStore` for Postgres + pgvector if you need scale.

## Limits

- Text PDFs only; scanned pages need OCR.
- BM25 is lexical: synonyms and paraphrases hurt recall (see the one miss above).
- The Dockerfile is provided and small, but the local `make dev` path is the one used for the
  screenshots in this repository.

## Structure

```
app/          config, extraction, chunking, BM25, answer + guard, store, FastAPI app
static/       one HTML page, one CSS file, one JS file (no build)
samples/      five-page sample PDF + 10-question eval set
scripts/      eval.py, bench.py
tests/        17 tests: chunking, retrieval, citation guard, API
docs/         architecture + metrics + screenshot (1280×769)
```

## Need this in production?

This repo is a reference implementation, not a product. If you want it adapted to your own corpus
and stack, or delivered with tests, CI, deployment and handover docs, that is work I take on —
see the [portfolio and case studies](https://me.starlightness.tech) and the
[technical notes](https://notes.starlightness.tech). Live demo: <https://demo.starlightness.tech>.
Issues and PRs welcome.

MIT licensed.
