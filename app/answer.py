"""Answer composition: extractive by default, LLM optional, citations always guarded."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .chunking import Chunk, is_heading
from .config import Settings
from .retrieval import Hit, tokenize

_CITATION = re.compile(r"\[p\.?\s*(\d+)\]", re.IGNORECASE)



@dataclass
class Answer:
    text: str
    mode: str
    citations: List[Dict[str, object]]
    supported: bool
    # Set by the SDK answerers: page numbers the model cited that were not retrieved
    # (already stripped from `text`), and why the extractive fallback was used, if it was.
    invalid: List[int] = field(default_factory=list)
    error: str = ""


def _sentence_score(sentence: str, question_terms: Sequence[str]) -> float:
    terms = set(tokenize(sentence))
    if not terms or not question_terms:
        return 0.0
    overlap = len(terms & set(question_terms))
    return overlap / len(question_terms)


def _select_sentences(
    question: str, hits: Sequence[Hit], limit: int = 2
) -> List[Tuple[str, Chunk]]:
    question_terms = tokenize(question)
    candidates: List[Tuple[float, str, Chunk]] = []
    seen: set = set()
    for hit in hits:
        for sentence in hit.chunk.sentences:
            if is_heading(sentence):
                continue
            key = sentence.lower()[:80]
            if key in seen:
                continue
            seen.add(key)
            base = _sentence_score(sentence, question_terms)
            if base <= 0:
                continue
            candidates.append((base * (1.0 + hit.score), sentence, hit.chunk))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(sentence, chunk) for _, sentence, chunk in candidates[:limit]]


def extractive_answer(question: str, hits: Sequence[Hit], min_score: float = 0.08) -> Answer:
    """Compose an answer from retrieved sentences, with the page each one came from."""
    if not hits or hits[0].score < min_score:
        return Answer(
            text="I could not find this in the document.",
            mode="extractive",
            citations=[],
            supported=False,
        )

    selected = _select_sentences(question, hits)
    if not selected:
        top = hits[0]
        candidates = [s for s in top.chunk.sentences if not is_heading(s)]
        sentence = candidates[0] if candidates else top.chunk.text
        selected = [(sentence, top.chunk)]

    parts: List[str] = []
    citations: List[Dict[str, object]] = []
    for sentence, chunk in selected:
        parts.append(f"{sentence} [p.{chunk.page}]")
        if chunk.chunk_id not in {c["chunk_id"] for c in citations}:
            citations.append(
                {
                    "page": chunk.page,
                    "chunk_id": chunk.chunk_id,
                    "snippet": sentence,
                    "score": next(
                        (hit.score for hit in hits if hit.chunk.chunk_id == chunk.chunk_id), 0.0
                    ),
                }
            )

    return Answer(
        text=" ".join(parts),
        mode="extractive",
        citations=citations,
        supported=True,
    )


def guard_citations(
    text: str, allowed_pages: Sequence[int]
) -> Tuple[str, List[int], List[int]]:
    """Drop page numbers that were never retrieved; report what was removed."""
    allowed = set(int(page) for page in allowed_pages)
    found = [int(match.group(1)) for match in _CITATION.finditer(text)]
    invalid = sorted({page for page in found if page not in allowed})
    if invalid:
        text = _CITATION.sub(
            lambda m: m.group(0) if int(m.group(1)) in allowed else "", text
        )
        text = re.sub(r"\s{2,}", " ", text).strip()
    used = sorted({page for page in found if page in allowed})
    return text, used, invalid


_LLM_SYSTEM = (
    "You answer questions about a document using only the numbered context. "
    "Every sentence must end with a citation in the form [p.N], where N is the page number "
    "shown in the context. Never invent a page number. If the context does not answer the "
    "question, reply with exactly NOT_FOUND."
)


def _llm_request(settings: Settings, prompt: str) -> Optional[str]:
    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": settings.llm_model,
            "temperature": 0,
            "max_tokens": 320,
            "messages": [
                {"role": "system", "content": _LLM_SYSTEM},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=settings.llm_timeout_s) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    try:
        return str(body["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError):
        return None


def llm_answer(
    settings: Settings, question: str, hits: Sequence[Hit]
) -> Optional[Answer]:
    """Ask the model, then keep only citations that point at a retrieved page."""
    if not settings.llm_enabled or not hits:
        return None

    context = "\n\n".join(
        f"[p.{hit.chunk.page}] (chunk {hit.chunk.chunk_id})\n{hit.chunk.text}" for hit in hits
    )
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer in at most two sentences."
    raw = _llm_request(settings, prompt)
    if raw is None or raw.upper().startswith("NOT_FOUND"):
        return None

    allowed = [hit.chunk.page for hit in hits]
    guarded, used, invalid = guard_citations(raw, allowed)
    if not used:
        return None

    citations: List[Dict[str, object]] = []
    for page in used:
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
        text=guarded,
        mode="llm",
        citations=citations,
        supported=True,
    )
