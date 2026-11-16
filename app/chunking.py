"""Sentence-aware chunking where every chunk owns exactly one page number."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Sequence

from .extract import Page

# Split after ., ! or ? when the next character starts a new sentence.
_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')
_MIN_WORDS = 12
_PAGE_FOOTER = re.compile(r"^page\s+\d+\s+of\s+\d+$", re.IGNORECASE)
_WRAP_INDICATOR = re.compile(r'[.!?:;]$')


def is_heading(sentence: str) -> bool:
    """A short line with no terminal punctuation is a heading, not a claim."""
    text = sentence.strip()
    if not text or text.endswith((".", "!", "?", ":", ";")):
        return False
    return len(text.split()) <= 10 and len(text) <= 70


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    page: int
    text: str
    sentences: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"chunk_id": self.chunk_id, "page": self.page, "text": self.text}


def _blocks(text: str) -> List[str]:
    """Rebuild logical blocks: headings stand alone, wrapped lines rejoin."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    blocks: List[str] = []
    for line in lines:
        if _PAGE_FOOTER.match(line):
            continue
        # A long line with no terminal punctuation is a wrapped paragraph line.
        if blocks and len(blocks[-1]) > 60 and not _WRAP_INDICATOR.search(blocks[-1]):
            blocks[-1] = blocks[-1] + " " + line
        else:
            blocks.append(line)
    return blocks


def split_sentences(text: str) -> List[str]:
    sentences: List[str] = []
    for block in _blocks(text):
        for part in _SENTENCE_SPLIT.split(block):
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences


def _word_count(text: str) -> int:
    return len(text.split())


def _group(sentences: Sequence[str], size: int, overlap: int) -> List[List[str]]:
    """Group sentences into fixed-size windows that share `overlap` sentences.

    The grouping keeps the sentence list intact: joining sentences into a string
    would lose the boundaries that headings depend on, and re-splitting that
    string would glue a heading back onto the sentence below it.
    """
    if size <= 0:
        raise ValueError("chunk size must be positive")
    overlap = max(0, min(overlap, size - 1))
    step = size - overlap
    groups: List[List[str]] = []
    for start in range(0, len(sentences), step):
        window = list(sentences[start : start + size])
        if not window:
            break
        groups.append(window)
        if start + size >= len(sentences):
            break
    return groups


def build_chunks(
    pages: Sequence[Page],
    size: int = 3,
    overlap: int = 1,
) -> List[Chunk]:
    """Chunk each page independently so a citation always resolves to one page."""
    chunks: List[Chunk] = []
    for page in pages:
        sentences = [s for s in split_sentences(page.text) if not is_heading(s)]
        if not sentences:
            continue
        groups = _group(sentences, size, overlap)

        # A trailing fragment is noise; fold it back into its neighbour.
        if len(groups) > 1 and _word_count(" ".join(groups[-1])) < _MIN_WORDS:
            groups[-2].extend(groups[-1])
            groups.pop()

        for position, group in enumerate(groups):
            chunks.append(
                Chunk(
                    chunk_id=f"p{page.number}-c{position + 1}",
                    page=page.number,
                    text=" ".join(group),
                    sentences=list(group),
                )
            )
    return chunks
