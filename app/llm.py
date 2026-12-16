"""LLM answerers: OpenAI or Anthropic SDK, with citations validated server-side.

The demo's core claim is that a citation is a test, not a feature. So the model is told to
cite ``[p.N]`` from the context, and then every citation in its reply is checked against
the set of pages that was actually retrieved. A citation to any other page is removed from
the text and reported in ``invalid`` — the answer still ships, but with one fewer claim.
If nothing survives, the caller falls back to the extractive answer.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from .chunking import Chunk  # noqa: F401  (re-exported for callers building prompts)
from .retrieval import Hit

_CITATION = re.compile(r"\[p\.?\s*(\d+)\]", re.IGNORECASE)


class LLMProviderUnavailable(RuntimeError):
    """Raised when the requested provider cannot run (missing key or package)."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    cited_pages: List[int]
    invalid_pages: List[int]
    raw_text: str


# ---------------------------------------------------------------------------
# Citation validation — provider independent
# ---------------------------------------------------------------------------


def validate_citations(text: str, allowed_pages: Sequence[int]) -> LLMResult:
    """Keep citations whose page is in ``allowed_pages``; strip and report the rest.

    A sentence that cited a fabricated page loses its citation but keeps its text, because
    the words may still be true; the reader just no longer has a page to check. The
    removed page numbers are returned so the API can surface ``invalid_citations``.
    """
    allowed = {int(page) for page in allowed_pages}
    found = [int(match.group(1)) for match in _CITATION.finditer(text)]
    invalid = sorted({page for page in found if page not in allowed})

    def _keep(match: "re.Match[str]") -> str:
        return match.group(0) if int(match.group(1)) in allowed else ""

    guarded = _CITATION.sub(_keep, text)
    if invalid:
        guarded = re.sub(r"[ \t]{2,}", " ", guarded)
        guarded = re.sub(r"\s+([.,;:!?])", r"\1", guarded).strip()
    used = sorted({page for page in found if page in allowed})
    return LLMResult(text=guarded, cited_pages=used, invalid_pages=invalid, raw_text=text)


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You answer questions about a document using only the numbered context below. "
    "Every sentence you write must end with a citation in the exact form [p.N], where N is "
    "the page number shown for that context block. Never invent a page number and never "
    "cite a page that is not in the context. If the context does not answer the question, "
    "reply with exactly NOT_FOUND."
)


def build_prompt(question: str, hits: Sequence[Hit]) -> str:
    context = "\n\n".join(
        f"[p.{hit.chunk.page}] (chunk {hit.chunk.chunk_id})\n{hit.chunk.text}" for hit in hits
    )
    return (
        f"Context:\n{context}\n\nQuestion: {question}\n"
        "Answer in at most two sentences, citing [p.N] after every sentence."
    )


ProviderCall = Callable[[str, str, str], str]  # (model, system, user) -> text


def _openai_call(model: str, system: str, user: str) -> str:
    import openai  # type: ignore[import-not-found]  (lazy: optional extra)

    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=320,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return str(response.choices[0].message.content or "").strip()


def _anthropic_call(model: str, system: str, user: str) -> str:
    import anthropic  # type: ignore[import-not-found]  (lazy: optional extra)

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    # Current Claude models reject `temperature` (sampling params were removed), so
    # determinism comes from the prompt alone. The fallback lets a safety refusal on a
    # newer model be retried server-side instead of ending the request.
    response = client.beta.messages.create(
        model=model,
        max_tokens=320,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()


PROVIDERS: Dict[str, Dict[str, str]] = {
    "openai": {
        "key_env": "OPENAI_API_KEY",
        "package": "openai",
        "model_env": "RAG_OPENAI_MODEL",
        "default_model": "gpt-4o-mini",
    },
    "anthropic": {
        "key_env": "ANTHROPIC_API_KEY",
        "package": "anthropic",
        "model_env": "RAG_ANTHROPIC_MODEL",
        "default_model": "claude-sonnet-5-5",
    },
}
_CALLS: Dict[str, ProviderCall] = {"openai": _openai_call, "anthropic": _anthropic_call}


def provider_available(name: str) -> bool:
    """True when the SDK is importable and its key is set. Never raises."""
    spec = PROVIDERS.get(name)
    if not spec or not os.environ.get(spec["key_env"], "").strip():
        return False
    try:
        __import__(spec["package"])
    except ImportError:
        return False
    return True


def provider_missing_reason(name: str) -> str:
    spec = PROVIDERS.get(name)
    if spec is None:
        return f"unknown answerer: {name}"
    try:
        __import__(spec["package"])
    except ImportError:
        return (
            f"the '{spec['package']}' package is required for --answerer {name}. "
            f"Install it with: pip install 'rag-citations-demo[{name}]' or pip install {spec['package']}"
        )
    if not os.environ.get(spec["key_env"], "").strip():
        return f"{spec['key_env']} is not set; --answerer {name} needs it"
    return ""


def provider_model(name: str) -> str:
    spec = PROVIDERS[name]
    return os.environ.get(spec["model_env"], "").strip() or spec["default_model"]


class LLMAnswerer:
    """Calls one provider and validates the reply's citations before returning it."""

    mode: str

    def __init__(self, name: str, call: Optional[ProviderCall] = None, model: Optional[str] = None):
        if name not in PROVIDERS:
            raise ValueError(f"unknown answerer: {name}")
        reason = provider_missing_reason(name) if call is None else ""
        if reason:
            raise LLMProviderUnavailable(reason)
        self.name = name
        self.mode = name
        self.model = model or provider_model(name)
        self._call = call or _CALLS[name]

    def answer(self, question: str, hits: Sequence[Hit]) -> Optional[LLMResult]:
        if not hits:
            return None
        raw = self._call(self.model, SYSTEM_PROMPT, build_prompt(question, hits))
        if not raw or raw.upper().startswith("NOT_FOUND"):
            return None
        result = validate_citations(raw, [hit.chunk.page for hit in hits])
        if not result.cited_pages:
            return None
        return result
