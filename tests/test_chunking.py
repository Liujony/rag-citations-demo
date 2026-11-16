from __future__ import annotations

from app.chunking import build_chunks, split_sentences
from app.extract import Page, normalize_text


def test_sentences_split_without_breaking_decimals_and_abbreviations():
    text = "BM25 uses k1 = 1.5 and b = 0.75. The default top-k is four! Is that enough?"
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0].endswith("0.75.")


def test_chunks_never_cross_a_page_boundary():
    pages = [
        Page(1, "Alpha beta gamma. Delta epsilon zeta. Eta theta iota. Kappa lambda mu."),
        Page(2, "One two three. Four five six. Seven eight nine. Ten eleven twelve."),
    ]
    chunks = build_chunks(pages, size=2, overlap=1)
    assert {chunk.page for chunk in chunks} == {1, 2}
    for chunk in chunks:
        words = set(chunk.text.split())
        assert not ({"Alpha"} <= words and {"Seven"} <= words)


def test_overlap_shares_a_sentence_between_neighbours():
    page = Page(1, "A one. B two. C three. D four. E five. F six. G seven.")
    chunks = build_chunks([page], size=3, overlap=1)
    assert len(chunks) >= 2
    assert "C three." in chunks[0].text
    assert "C three." in chunks[1].text


def test_short_trailing_fragment_is_merged():
    page = Page(1, "One two three four five six. Seven eight nine ten eleven twelve. Tiny tail.")
    chunks = build_chunks([page], size=2, overlap=0)
    assert len(chunks) == 1, "a two-word tail should not become its own chunk"
    assert "Tiny tail." in chunks[0].text


def test_normalize_repairs_hyphenated_line_breaks():
    assert normalize_text("retrie-\nval works\nwell") == "retrieval works\nwell"


def test_headings_stay_separate_from_the_paragraph_below():
    page = Page(1, "PART ONE · THE SIGNAL\nWhy citations matter\nA citation lets a reader verify a claim.")
    sentences = split_sentences(page.text)
    assert sentences[:2] == ["PART ONE · THE SIGNAL", "Why citations matter"]
    assert sentences[2] == "A citation lets a reader verify a claim."


def test_wrapped_paragraph_lines_rejoin():
    page = Page(
        1,
        "A long paragraph line that was wrapped by the PDF exporter and has no\n"
        "terminal punctuation before the break continues here.",
    )
    sentences = split_sentences(page.text)
    assert len(sentences) == 1
    assert "continues here." in sentences[0]
