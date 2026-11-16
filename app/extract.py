"""PDF text extraction that keeps page numbers attached to text."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import List, Tuple

from pypdf import PdfReader


class UnreadablePDF(ValueError):
    """Raised when a file cannot be parsed as a text PDF."""


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as shown to the reader
    text: str


_WS = re.compile(r"[ \t\u00a0]+")


def normalize_text(raw: str) -> str:
    """Repair hyphenation at line breaks, collapse runs of inline whitespace.

    Line breaks are preserved: they carry the heading/paragraph structure that
    :func:`app.chunking.split_sentences` uses to keep headings out of answers.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "retrie-\nval" -> "retrieval"
    lines = [_WS.sub(" ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def extract_pages(data: bytes, max_pages: int = 200) -> Tuple[List[Page], int]:
    """Return the non-empty pages and the total page count of the document."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # pragma: no cover - depends on the file
                raise UnreadablePDF("password-protected PDF") from exc
        total = len(reader.pages)
        if total == 0:
            raise UnreadablePDF("the PDF has no pages")

        pages: List[Page] = []
        for index, page in enumerate(reader.pages[:max_pages], start=1):
            text = normalize_text(page.extract_text() or "")
            if text.strip():
                pages.append(Page(number=index, text=text))
    except UnreadablePDF:
        raise
    except Exception as exc:
        raise UnreadablePDF("this file is not a readable PDF") from exc

    if not pages:
        raise UnreadablePDF("no extractable text found (is this a scanned PDF?)")

    return pages, total
