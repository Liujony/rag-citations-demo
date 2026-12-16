from __future__ import annotations

import sys

import pytest

from app.chunking import Chunk
from app.llm import (
    LLMAnswerer,
    LLMProviderUnavailable,
    validate_citations,
    provider_missing_reason,
)
from app.retrieval import Hit


def _hits(*pages: int) -> list:
    return [
        Hit(
            chunk=Chunk(chunk_id=f"p{p}-c1", page=p, text=f"Text from page {p}.", sentences=[f"Text from page {p}."]),
            score=1.0,
        )
        for p in pages
    ]


# --- validate_citations: the server-side test every answer must pass -------------------

def test_valid_citations_are_kept_and_listed():
    result = validate_citations("Claim one [p.2]. Claim two [p.3].", [2, 3])
    assert result.cited_pages == [2, 3]
    assert result.invalid_pages == []
    assert "[p.2]" in result.text and "[p.3]" in result.text


def test_fabricated_page_id_is_rejected_and_stripped():
    """The core claim: a page the retriever never returned cannot survive validation."""
    result = validate_citations("Claim one [p.2]. Invented claim [p.99].", [2, 3])
    assert result.cited_pages == [2]
    assert result.invalid_pages == [99]
    assert "[p.99]" not in result.text
    assert "[p.2]" in result.text
    # The sentence's words stay; only the unverifiable citation is removed.
    assert "Invented claim" in result.text


def test_citation_to_a_real_but_unretrieved_page_is_rejected():
    """Page 4 exists in the document but was not in the context — still a fabrication."""
    result = validate_citations("Claim [p.4].", [2, 3])
    assert result.cited_pages == []
    assert result.invalid_pages == [4]


def test_every_citation_is_checked_not_just_the_first():
    result = validate_citations("a [p.2] b [p.7] c [p.3] d [p.7]", [2, 3])
    assert result.cited_pages == [2, 3]
    assert result.invalid_pages == [7]  # deduplicated, sorted
    assert result.text.count("[p.7]") == 0


def test_citation_formats_are_tolerated():
    result = validate_citations("x [P.3] y [p 2] z", [2, 3])
    assert result.cited_pages == [2, 3]


def test_text_without_citations_yields_no_pages():
    result = validate_citations("No citations here.", [2])
    assert result.cited_pages == [] and result.invalid_pages == []


# --- LLMAnswerer: wraps a provider call and refuses to ship an unverified answer ---------

def test_answerer_returns_none_when_model_cites_nothing_valid():
    def fake_call(model, system, user):
        return "The answer is on page 12 [p.12]."

    answerer = LLMAnswerer("openai", call=fake_call)
    assert answerer.answer("q?", _hits(2, 3)) is None


def test_answerer_returns_none_on_not_found():
    answerer = LLMAnswerer("anthropic", call=lambda m, s, u: "NOT_FOUND")
    assert answerer.answer("q?", _hits(2)) is None


def test_answerer_passes_through_valid_citations_and_reports_bad_ones():
    def fake_call(model, system, user):
        assert "[p.2]" in user and "[p.3]" in user  # context carries the page ids
        return "First [p.2]. Second [p.55]. Third [p.3]."

    answerer = LLMAnswerer("openai", call=fake_call, model="test-model")
    result = answerer.answer("q?", _hits(2, 3))
    assert result is not None
    assert result.cited_pages == [2, 3]
    assert result.invalid_pages == [55]
    assert "[p.55]" not in result.text


def test_answerer_with_no_hits_does_not_call_the_model():
    calls = []
    answerer = LLMAnswerer("openai", call=lambda *a: calls.append(a) or "x [p.1]")
    assert answerer.answer("q?", []) is None
    assert calls == []


def test_answerer_requires_key_or_package_when_no_call_is_injected(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(LLMProviderUnavailable):
        LLMAnswerer("openai")
    assert "openai" in provider_missing_reason("openai")
    assert "anthropic" in provider_missing_reason("anthropic")


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError):
        LLMAnswerer("gemini")
