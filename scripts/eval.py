#!/usr/bin/env python3
"""Citation quality on the bundled question set, in every mode that can run here.

Measures, with no server:

* page hit@3   — was an expected page among the top 3 retrieved chunks?
* cited page   — does the answer cite an expected page?
* answer text  — does the answer contain the expected phrase?

Runs each combination of ``--retrieval`` x ``--answerer`` that is available offline and
records ``mode`` per run. Online modes (OpenAI / Anthropic, OpenAI embeddings) are
**skipped, not failed**, when their key or package is missing; the skip reason is written
to the artifact so a reader can tell "not measured" from "measured zero".

Run: python scripts/eval.py                 # all available modes → eval-results.json
     python scripts/eval.py --retrieval pgvector --answerer extractive
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.answer import Answer, extractive_answer, guard_citations  # noqa: E402
from app.chunking import build_chunks  # noqa: E402
from app.embeddings import make_embedder  # noqa: E402
from app.extract import extract_pages  # noqa: E402
from app.hybrid import HybridRetriever  # noqa: E402
from app.llm import LLMAnswerer, LLMProviderUnavailable  # noqa: E402
from app.modes import ANSWERER_MODES, RETRIEVAL_MODES, skip_reason  # noqa: E402
from app.retrieval import BM25Index, Hit  # noqa: E402
from app.vector_store import InMemoryVectorStore  # noqa: E402

SAMPLE_PDF = ROOT / "samples" / "citations-field-guide.pdf"
QUESTIONS = ROOT / "samples" / "questions.json"
OUT = ROOT / "eval-results.json"

# Which combinations the harness attempts, in artifact order. The default run evaluates
# both offline-capable retrieval modes with the extractive answerer.
OFFLINE_GRID = [
    ("bm25", "extractive", "local"),
    ("pgvector", "extractive", "local"),
]


def _label(retrieval: str, answerer: str, embedder: str) -> str:
    if retrieval == "bm25":
        return f"{retrieval}+{answerer}"
    return f"{retrieval}({embedder}-embed)+{answerer}"


def _build_index(retrieval: str, embedder_name: str, chunks, document_id: str):
    if retrieval == "bm25":
        return BM25Index(chunks), None
    embedder = make_embedder(embedder_name)
    store = InMemoryVectorStore()  # the eval never needs a server: same interface, exact cosine
    return None, HybridRetriever(chunks, embedder, store, document_id)


def _search(index, hybrid, question: str, top_k: int) -> List[Hit]:
    if hybrid is not None:
        return hybrid.search(question, top_k=top_k)
    return index.search(question, top_k=top_k)


def _answer(answerer_name: str, answerer, question: str, hits: List[Hit], min_score: float) -> Answer:
    """Compose with the requested answerer; fall back to extractive exactly like the server."""
    if answerer is None:
        return extractive_answer(question, hits, min_score=min_score)
    try:
        result = answerer.answer(question, hits)
    except Exception as exc:  # transport/API error: record the fallback, never crash the eval
        answer = extractive_answer(question, hits, min_score=min_score)
        answer.error = f"{answerer_name} call failed: {type(exc).__name__}"
        return answer
    if result is None:
        answer = extractive_answer(question, hits, min_score=min_score)
        answer.error = f"{answerer_name} returned no usable citation"
        return answer
    citations = []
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
        text=result.text, mode=answerer_name, citations=citations, supported=True,
        invalid=list(result.invalid_pages),
    )


def run_mode(
    retrieval: str,
    answerer_name: str,
    embedder_name: str,
    questions: Sequence[dict],
    chunks,
    document_id: str,
    min_score: float,
    top_k: int = 3,
) -> Dict[str, object]:
    index, hybrid = _build_index(retrieval, embedder_name, chunks, document_id)
    answerer = None
    if answerer_name != "extractive":
        answerer = LLMAnswerer(answerer_name)

    rows = []
    hit3 = cited = text_hits = invalid_total = fallbacks = 0
    for item in questions:
        hits = _search(index, hybrid, item["question"], top_k)
        retrieved_pages = [hit.chunk.page for hit in hits]
        answer = _answer(answerer_name, answerer, item["question"], hits, min_score)
        # Same belt-and-braces guard the server applies.
        answer.text, _used, _invalid = guard_citations(answer.text, [c.page for c in chunks])
        cited_pages = [citation["page"] for citation in answer.citations]
        page_hit = any(page in item["expected_pages"] for page in retrieved_pages)
        citation_hit = any(page in item["expected_pages"] for page in cited_pages)
        text_hit = item["must_include"].lower() in answer.text.lower()
        hit3 += int(page_hit)
        cited += int(citation_hit)
        text_hits += int(text_hit)
        invalid_total += len(answer.invalid)
        fallbacks += int(bool(answer.error))
        rows.append(
            {
                "question": item["question"],
                "expected": item["expected_pages"],
                "retrieved": retrieved_pages,
                "cited": cited_pages,
                "page_hit_at_3": page_hit,
                "cited_page_hit": citation_hit,
                "answer_contains_expected": text_hit,
                "answer_mode": answer.mode,
                "invalid_citations": answer.invalid,
                "fallback_reason": answer.error or None,
            }
        )

    total = len(questions)
    return {
        "mode": _label(retrieval, answerer_name, embedder_name),
        "retrieval": retrieval,
        "answerer": answerer_name,
        "embedder": embedder_name if retrieval == "pgvector" else None,
        "document": SAMPLE_PDF.name,
        "pages": max((chunk.page for chunk in chunks), default=0),
        "chunks": len(chunks),
        "questions": total,
        "page_hit_at_3": f"{hit3}/{total}",
        "cited_page_hit": f"{cited}/{total}",
        "answer_text_hit": f"{text_hits}/{total}",
        "invalid_citations_dropped": invalid_total,
        "fallbacks": fallbacks,
        "rows": rows,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--retrieval", choices=RETRIEVAL_MODES, help="run only this retrieval mode")
    parser.add_argument("--answerer", choices=ANSWERER_MODES, help="run only this answerer")
    args = parser.parse_args(argv)

    data = SAMPLE_PDF.read_bytes()
    pages, total_pages = extract_pages(data)
    chunks = build_chunks(pages, size=3, overlap=1)
    questions = json.loads(QUESTIONS.read_text())

    grid: List[tuple] = []
    if args.retrieval or args.answerer:
        for retrieval in ([args.retrieval] if args.retrieval else RETRIEVAL_MODES):
            for answerer in ([args.answerer] if args.answerer else ANSWERER_MODES):
                grid.append((retrieval, answerer, "local"))
    else:
        grid = list(OFFLINE_GRID)

    runs: List[Dict[str, object]] = []
    skipped: List[Dict[str, str]] = []
    worst = 0
    for retrieval, answerer, embedder in grid:
        label = _label(retrieval, answerer, embedder)
        # The eval always uses the in-process store, so Postgres reachability is irrelevant
        # for the pgvector+local run; only keys and packages can make a mode unavailable.
        reason = skip_reason(retrieval, answerer, embedder, store_kind="memory")
        if reason:
            skipped.append({"mode": label, "reason": reason})
            print(f"  [skip] {label}: {reason}")
            continue
        try:
            run = run_mode(retrieval, answerer, embedder, questions, chunks, "eval", min_score=0.08)
        except (LLMProviderUnavailable, ImportError) as exc:
            skipped.append({"mode": label, "reason": str(exc)})
            print(f"  [skip] {label}: {exc}")
            continue
        runs.append(run)
        worst = max(worst, len(questions) - _num(run["cited_page_hit"]))
        print(
            f"  [{label}] page hit@3 {run['page_hit_at_3']}  cited {run['cited_page_hit']}  "
            f"text {run['answer_text_hit']}  dropped {run['invalid_citations_dropped']} bad citation(s)"
        )

    if not runs:
        print("no mode could run; nothing measured", file=sys.stderr)
        return 1

    # The artifact keeps the default run first and in the original shape so /api/eval and
    # toolkit/profile_facts.py keep reading the same keys.
    default_run = next((r for r in runs if r["retrieval"] == "bm25" and r["answerer"] == "extractive"), runs[0])
    result = {
        "document": default_run["document"],
        "pages": default_run["pages"],
        "chunks": default_run["chunks"],
        "questions": default_run["questions"],
        "page_hit_at_3": default_run["page_hit_at_3"],
        "cited_page_hit": default_run["cited_page_hit"],
        "mode": default_run["mode"],
        "modes": {run["mode"]: {k: v for k, v in run.items() if k != "rows"} for run in runs},
        "skipped": skipped,
        "rows": default_run["rows"],
        "all_rows": {run["mode"]: run["rows"] for run in runs},
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    print()
    print(f"document : {default_run['document']}  ({total_pages} pages, {len(chunks)} chunks)")
    print(f"questions: {len(questions)}")
    print(f"modes run: {', '.join(r['mode'] for r in runs) or '-'}")
    if skipped:
        print(f"modes skipped (not failed): {', '.join(s['mode'] for s in skipped)}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0 if worst == 0 else 1


def _num(fraction: str) -> int:
    return int(str(fraction).split("/")[0])


if __name__ == "__main__":
    raise SystemExit(main())
