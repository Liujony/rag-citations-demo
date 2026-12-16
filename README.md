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

The full write-up — invariants, the citation guard, the eval, and the failure modes — is in
[docs/architecture.md](docs/architecture.md).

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
make test           # 69 pytest tests, no network
make eval           # 10-question citation eval  → eval-results.json
make bench          # 40 end-to-end /api/ask runs → bench-results.json
```

Docker:

```bash
docker build -t rag-citations-demo .
docker run --rm -p 8000:8000 rag-citations-demo
```

## Modes

Two independent axes. Defaults are the zero-dependency path above; nothing falls back
silently — a mode that cannot run exits with a message naming the missing piece.

| Retrieval | Answerer | What it needs | Command |
|---|---|---|---|
| `bm25` | `extractive` | nothing | `make dev` |
| `pgvector` | `extractive` | Docker (Postgres + pgvector) | `make pgvector-demo` |
| `pgvector` | `extractive` | nothing — in-process store, same code path | `make pgvector-local` |
| `bm25` | `openai` | `OPENAI_API_KEY`, `pip install -r requirements-openai.txt` | `python -m app.cli --answerer openai` |
| `bm25` | `anthropic` | `ANTHROPIC_API_KEY`, `pip install -r requirements-anthropic.txt` | `python -m app.cli --answerer anthropic` |
| `pgvector` | `openai` / `anthropic` | both of the above | `python -m app.cli --retrieval pgvector --answerer anthropic` |

Any combination can be passed to `python -m app.cli`. `--embedder openai` switches the
pgvector embeddings from the local fallback to OpenAI `text-embedding-3-small`
(`OPENAI_API_KEY`). Models are overridable with `RAG_OPENAI_MODEL` / `RAG_ANTHROPIC_MODEL`.

**Citations are a test, not a feature.** In `openai` / `anthropic` mode the model is told to
cite `[p.N]` from the context it was given, and every citation is then validated
server-side against the pages that were actually retrieved. A citation to any other page —
fabricated, or real-but-unretrieved — is stripped from the answer and reported in
`invalid_citations`. If no citation survives, the answer falls back to extractive and the
response says why in `fallback_reason`. The provider clients are imported lazily; without
the key or package the mode is refused with a one-line fix.

**pgvector mode** embeds every chunk into a `vector(N)` column, retrieves a candidate pool
with the cosine operator `<=>`, and reranks that pool with BM25; the two ranks are fused
by reciprocal rank. The default embedder is a deterministic local hash (no network, same
vector on every machine), which makes the whole path testable offline. It is a bag of
tokens, not a semantic model — set `--embedder openai` for real embeddings. If Postgres is
unreachable the server answers `503` with the reason; it never serves BM25 results under a
pgvector label.

## Measured, not asserted

Every number below was produced by the command shown, on the date shown, on this machine.
Re-run the command and compare against `eval-results.json` / `bench-results.json`.

| Metric | Value | How measured |
|---|---|---|
| Citation page hits, `bm25+extractive` | **9 / 10** | `make eval`, 2026-12-15 (10 questions, 5-page PDF) |
| Page hit@3, `pgvector(local-embed)+extractive` | **10 / 10** | `make eval`, 2026-12-15 |
| Citation page hits, `pgvector(local-embed)+extractive` | **9 / 10** | `make eval`, 2026-12-15 |
| Latency, p50 / p95, `bm25+extractive` | **6.12 ms / 10.09 ms** | `make bench`, 2026-12-15 (40 runs, local) |
| Keys required to run the default | **0** | `make dev` with an empty environment |

The bm25 miss is a lexical gap, not a hidden fix: the question says "cites", the document
says "citation", and BM25 only sees tokens. It is left in `eval-results.json` on purpose.
Hybrid retrieval closes that gap — the right page reaches the top 3 for all 10 questions —
but the extractive answerer still picks a page-2 sentence for that question because it
shares more question terms. Retrieval improved; the sentence selector did not. That 9/10 is
also left in on purpose. An honest 9/10 is more useful than a curated 10/10.

![Metrics](docs/metrics.png)

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/documents` | Upload a PDF (multipart, ≤20 MB) → `{document_id, pages, chunks}` |
| `POST` | `/api/ask` | `{document_id, question}` → answer + citations + retrieved chunks |
| `GET` | `/api/demo` | Load the bundled sample once |
| `GET` | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents/{id}` | Drop a document |
| `GET` | `/api/eval` | Return `eval-results.json`; `404` JSON if it has not been generated |
| `GET` | `/api/health` | `{status, version, uptime_s, mode, documents}` |

The sidebar Eval panel is a read-only render of `GET /api/eval`: 10 questions, each with the
retrieved and cited pages. The one miss is highlighted instead of hidden. Interactive docs at
`/docs`.

## Design notes

- **Page-scoped chunks** are the whole trick. A chunk that spans pages 3–4 can only cite one of
  them, which is how demos end up with confidently wrong page numbers.
- **Headings are not claims.** Short lines without terminal punctuation are split off before
  chunking, so an answer never opens with a section title.
- **The guard is mode-independent.** LLM output is parsed for `[p.N]` and checked against the
  retrieved pages; if nothing survives, the request falls back to the extractive answer.
- **In-memory store.** One process, no persistence — this is a demo of the citation path, not a
  document platform. In `pgvector` mode the document registry stays in memory and each
  document also carries a `HybridRetriever` whose embeddings live in Postgres; the vector
  store is behind one interface (`app/vector_store.py`) so the real SQL and the in-process
  exact-cosine store are interchangeable.

## Limits

- Text PDFs only; scanned pages need OCR.
- BM25 is lexical: synonyms and paraphrases hurt recall (see the one miss above). `pgvector`
  mode with the default local embedder is *also* lexical — it hashes tokens — so it widens
  the candidate pool but does not resolve synonyms; use `--embedder openai` for that.
- The local embedder is a testing fallback, not a semantic model. No quality claim is made
  for OpenAI embeddings or the `openai` / `anthropic` answerers: those modes were not
  measured here (no keys on the machine that produced the numbers above).
- The Dockerfile is provided and small, but the local `make dev` path is the one used for the
  screenshots in this repository.

## Structure

```
app/          config, extraction, chunking, BM25, answer + guard, store, FastAPI app
static/       one HTML page, one CSS file, one JS file (no build)
samples/      five-page sample PDF + 10-question eval set
scripts/      eval.py (all available modes), bench.py
tests/        69 tests: chunking, retrieval, citation guard, citation validation,
              pgvector SQL + hybrid ranker, CLI parsing, API, eval + health contracts
docs/         architecture write-up + SVG/PNG, metrics, screenshot (1280×769)
```

## Need this in production?

This repo is a reference implementation, not a product. If you want it adapted to your own corpus
and stack, or delivered with tests, CI, deployment and handover docs, that is work I take on —
see the [portfolio and case studies](https://me.starlightness.tech) and the
[technical notes](https://notes.starlightness.tech). Live demo: <https://demo.starlightness.tech>.
Issues and PRs welcome.

MIT licensed.
