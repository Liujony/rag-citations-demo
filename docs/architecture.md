# Architecture

This is the long-form companion to the diagram in `docs/architecture.svg`. It documents the
request path, the invariants that make citations checkable, and the places where the demo
deliberately stops.

![Architecture](architecture.svg)

## The pipeline

```
browser ──► FastAPI ──► ingest (pypdf → page text) ──► chunk (page-bounded)
                                                              │
                                                              ▼
                         JSON/UI ◄── citation guard ◄── answer ◄── BM25 (top-k)
                                                              │
                                                              └── LLM (optional)
```

### 1. Ingest — `app/extract.py`

`pypdf` extracts text page by page. Every page keeps its 1-based number; a page with no text is
kept in the page count but produces no chunks. The upload endpoint enforces the limits before
parsing: `RAG_MAX_UPLOAD_MB` (20 MB default) and `RAG_MAX_PAGES` (200 default). A PDF that
yields no text is a `400`, not an empty index.

### 2. Chunk — `app/chunking.py:88`

The chunker is where the citation guarantee is actually made:

- sentences are split with a conservative regex (`app/chunking.py:12`), then wrapped lines are
  rejoined (`_blocks`);
- headings — short lines without terminal punctuation — are removed before grouping
  (`is_heading`, `app/chunking.py:18`);
- each page is chunked **independently**, in windows of 3 sentences with 1 sentence of overlap
  (`_group`, `app/chunking.py:66`);
- the chunk id is `p{page}-c{n}`, and `Chunk.page` is the only page the chunk can ever cite.

The invariant is simple and testable: **one chunk belongs to exactly one page**. A chunk that
spans pages 3–4 has no honest answer to "which page?", which is how RAG demos end up with
confident but wrong page numbers.

### 3. Retrieve — `app/retrieval.py:43`

Okapi BM25 with `k1 = 1.5`, `b = 0.75`, a small stopword list, and a naive plural fold. The
default `top_k` is 4 (`RAG_TOP_K`), and the minimum score for a supported answer is `0.08`
(`RAG_MIN_SCORE`).

This build ships **BM25 only** — no embeddings, no vector database, no model call. That is a
deliberate trade: the demo's claim is about citation correctness, and a lexical retriever is
easy to inspect. The retrieval boundary is `BM25Index.search(query, top_k)`; an embedding index
can be added behind the same call without changing the answer or guard layers. The eval's one
miss (see below) is a lexical-gap failure that an embedding index would likely fix, which is
exactly why the miss is left in the artifact.

### 4. Answer — `app/answer.py:58`

The default path is extractive: score sentences from the retrieved chunks by question-term
overlap, weighted by the chunk's BM25 score, and emit at most two sentences with `[p.N]`
appended. If the top hit is below `min_score`, the answer is
`"I could not find this in the document."` with `supported: false`.

The optional LLM path (`app/answer.py:151`) is enabled only when both `RAG_LLM_BASE_URL` and
`RAG_LLM_MODEL` are set. It uses an OpenAI-compatible `chat/completions` call with
`temperature: 0`, a two-sentence limit, and a `NOT_FOUND` escape. A timeout or malformed
response returns `None` and falls back to the extractive answer — the demo degrades, it does
not hang.

### 5. Citation guard — `app/answer.py:99`

The guard runs on **both** modes. It:

1. parses every `[p.N]` from the answer text;
2. builds the allowed set from the pages of the retrieved chunks;
3. removes citations whose page is not in that set;
4. reports what was removed in `invalid_citations`.

If the LLM answer has no surviving citation, the handler falls back to the extractive answer.
The guard does not make an answer true; it makes the citation honest. That is the minimum for a
document assistant a reviewer can check.

### 6. API and UI

`POST /api/ask` returns the same envelope the UI renders:

```json
{
  "answer": "The retriever uses BM25 with k1 = 1.5 and b = 0.75. [p.4]",
  "mode": "extractive",
  "supported": true,
  "citations": [{"page": 4, "chunk_id": "p4-c1", "snippet": "…", "score": 7.83}],
  "retrieved": [{"chunk_id": "p4-c1", "page": 4, "text": "…", "score": 7.83}],
  "latency_ms": 1.2,
  "invalid_citations": []
}
```

The UI (`static/app.js`) renders the answer, turns each citation into a button, and highlights
the matching retrieved passage. There is no build step and no framework.

## API surface

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/documents` | Upload and index a PDF (multipart, ≤20 MB) |
| `POST` | `/api/ask` | Answer a question against one document |
| `GET` | `/api/demo` | Index the bundled sample once |
| `GET` | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents/{id}` | Drop a document |
| `GET` | `/api/eval` | Return `eval-results.json`; `404` if it has never been generated |
| `GET` | `/api/health` | `{status, version, uptime_s, mode, documents}` |

`/api/eval` is a read of the artifact `make eval` writes, not a live re-run. A missing artifact
is a `404` with a JSON `detail`, so a dashboard can distinguish "not measured" from "measured
zero". The Eval panel in the sidebar renders the same payload: 10 rows, each with the retrieved
and cited pages, and the one miss called out instead of hidden.

## Request lifecycle

1. FastAPI validates the JSON body (`AskRequest`); an unknown `document_id` is a `404`.
2. The handler fetches the in-memory `Document`, runs `index.search`, then `extractive_answer`
   or `llm_answer`.
3. `guard_citations` filters page numbers against the retrieved pages.
4. The handler measures `latency_ms` around retrieval + answer + guard and returns the envelope.

The store is in-memory and process-local (`app/store.py`). One uvicorn worker is the intended
shape; there is no persistence, no cross-process cache, and no document platform behind this.
Swapping `DocumentStore` for Postgres + pgvector is the scale path, not a hidden feature.

## Eval — `scripts/eval.py`

The eval is deliberately small: one 5-page PDF, 16 chunks, 10 questions with known answer pages.
For each question it records:

- `page_hit_at_3` — was an expected page in the top 3 retrieved chunks?
- `cited_page_hit` — did the final answer cite an expected page?
- `answer_contains_expected` — does the answer contain the expected phrase?
- the `retrieved` and `cited` page lists, so a failure can be inspected.

It runs every retrieval × answerer combination that is available offline and records `mode`
per run; combinations that need a key or a server are written to `skipped` with the reason,
never counted as failures. Two modes are measured here:

| mode | page hit@3 | cited page hit |
|---|---|---|
| `bm25+extractive` | 9/10 | 9/10 |
| `pgvector(local-embed)+extractive` | 10/10 | 9/10 |

The bm25 miss is a retrieval failure (question 10 asks "cites", the document says
"citation"). Hybrid retrieval fixes the retrieval half — page 5 reaches the top 3 — but the
extractive sentence selector still prefers a page-2 sentence that shares more question
terms, so the cited-page number does not move. Both misses stay in `eval-results.json` on
purpose: a curated 10/10 would hide the failure modes the eval exists to find.

## Failure modes and limits

- **Text PDFs only.** Scanned pages need OCR; `pypdf` will return little or nothing.
- **Lexical retrieval.** Synonyms and paraphrases hurt recall; BM25 cannot see them. The
  default `pgvector` embedder hashes tokens, so it is lexical too — it widens the candidate
  pool, it does not resolve synonyms. `--embedder openai` is the semantic path.
- **One page per chunk.** This is the guarantee, and it is also a constraint: a claim that
  genuinely spans two pages can only cite one of them.
- **No persistence for the document registry.** A restart loses uploaded documents; only the
  pgvector embeddings persist (in the Postgres volume).
- **LLM paths are optional and unmeasured here.** The shipped numbers are extractive mode with
  zero API keys. There is no latency or quality claim for the `openai` / `anthropic` answerers
  or OpenAI embeddings; their citation validation is tested with fake provider calls.
