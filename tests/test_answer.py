from __future__ import annotations

from app.answer import extractive_answer, guard_citations
from app.chunking import build_chunks
from app.extract import Page
from app.retrieval import BM25Index

PAGES = [
    Page(1, "The answer latency budget is three seconds end to end on a laptop."),
    Page(2, "A citation lets a reader verify a claim in one click."),
    Page(3, "Chunks are three sentences with one sentence of overlap and never cross a page."),
    Page(4, "The retriever uses BM25 with k1 = 1.5 and b = 0.75. The default top-k is four chunks."),
    Page(5, "The most common failure is a correct answer with a wrong page number."),
]


def _index() -> BM25Index:
    return BM25Index(build_chunks(PAGES, size=2, overlap=1))


def test_retrieval_ranks_the_page_that_answers_the_question():
    hits = _index().search("What BM25 parameters are used?", top_k=3)
    assert hits[0].chunk.page == 4


def test_extractive_answer_cites_the_source_page():
    index = _index()
    hits = index.search("What is the most common failure mode?", top_k=3)
    answer = extractive_answer("What is the most common failure mode?", hits)
    assert answer.supported
    assert "[p.5]" in answer.text
    assert answer.citations[0]["page"] == 5


def test_answer_is_unsupported_when_scores_are_too_low():
    answer = extractive_answer("What is the capital of France?", [], min_score=10.0)
    assert not answer.supported
    assert answer.citations == []


def test_citation_guard_drops_pages_that_were_not_retrieved():
    text, used, invalid = guard_citations("Sentence one [p.4]. Sentence two [p.9].", [4])
    assert used == [4]
    assert invalid == [9]
    assert "[p.9]" not in text
    assert "[p.4]" in text
