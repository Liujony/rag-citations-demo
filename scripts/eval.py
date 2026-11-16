#!/usr/bin/env python3
"""Citation quality on the bundled question set.

Measures, with no server and no API key:

* page hit@3   — was an expected page among the top 3 retrieved chunks?
* cited page   — does the answer cite an expected page?
* answer text  — does the answer contain the expected phrase?

Run: python scripts/eval.py  (writes eval-results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.answer import extractive_answer  # noqa: E402
from app.chunking import build_chunks  # noqa: E402
from app.extract import extract_pages  # noqa: E402
from app.retrieval import BM25Index  # noqa: E402

SAMPLE_PDF = ROOT / "samples" / "citations-field-guide.pdf"
QUESTIONS = ROOT / "samples" / "questions.json"
OUT = ROOT / "eval-results.json"


def main() -> int:
    data = SAMPLE_PDF.read_bytes()
    pages, total = extract_pages(data)
    chunks = build_chunks(pages, size=3, overlap=1)
    index = BM25Index(chunks)

    questions = json.loads(QUESTIONS.read_text())
    rows = []
    hit3 = cited = 0
    for item in questions:
        hits = index.search(item["question"], top_k=3)
        retrieved_pages = [hit.chunk.page for hit in hits]
        answer = extractive_answer(item["question"], hits)
        cited_pages = [citation["page"] for citation in answer.citations]
        page_hit = any(page in item["expected_pages"] for page in retrieved_pages)
        citation_hit = any(page in item["expected_pages"] for page in cited_pages)
        text_hit = item["must_include"].lower() in answer.text.lower()
        hit3 += int(page_hit)
        cited += int(citation_hit)
        rows.append(
            {
                "question": item["question"],
                "expected": item["expected_pages"],
                "retrieved": retrieved_pages,
                "cited": cited_pages,
                "page_hit_at_3": page_hit,
                "cited_page_hit": citation_hit,
                "answer_contains_expected": text_hit,
            }
        )

    total_questions = len(questions)
    result = {
        "document": SAMPLE_PDF.name,
        "pages": total,
        "chunks": len(chunks),
        "questions": total_questions,
        "page_hit_at_3": f"{hit3}/{total_questions}",
        "cited_page_hit": f"{cited}/{total_questions}",
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    print(f"document : {SAMPLE_PDF.name}  ({total} pages, {len(chunks)} chunks)")
    print(f"questions: {total_questions}")
    print(f"page hit@3     : {hit3}/{total_questions}")
    print(f"cited page hit : {cited}/{total_questions}")
    print()
    for row in rows:
        mark = "ok " if row["cited_page_hit"] else "MISS"
        print(f"  [{mark}] p{row['expected']} cited {row['cited']}  {row['question']}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0 if cited == total_questions else 1


if __name__ == "__main__":
    raise SystemExit(main())
