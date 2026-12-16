"""A small, explainable BM25 retriever (no ML dependencies)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had has have
    how i if in into is it its just like may me might more most must my no not of on or
    our out over should so some such than that the their them then there these they this
    those to too up us was we were what when where which while who why will with would
    you your
    """.split()
)


def tokenize(text: str) -> List[str]:
    tokens: List[str] = []
    for token in _TOKEN.findall(text.lower()):
        if len(token) < 2 or token in STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


@dataclass
class Hit:
    chunk: Chunk
    score: float


class BM25Index:
    """Okapi BM25 with the classic k1/b defaults."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_tokens: List[List[str]] = [tokenize(chunk.text) for chunk in self.chunks]
        self._doc_len: List[int] = [len(tokens) for tokens in self._doc_tokens]
        self._avg_len = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0
        self._df: Dict[str, int] = Counter()
        for tokens in self._doc_tokens:
            for term in set(tokens):
                self._df[term] += 1
        total = len(self._doc_tokens)
        self._idf: Dict[str, float] = {
            term: math.log(1.0 + (total - df + 0.5) / (df + 0.5))
            for term, df in self._df.items()
        }

    def _score(self, index: int, terms: Sequence[str]) -> float:
        """Okapi BM25 for one document against the query terms."""
        counts = Counter(self._doc_tokens[index])
        length = self._doc_len[index] or 1
        score = 0.0
        for term in terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            idf = self._idf.get(term, 0.0)
            denominator = frequency + self.k1 * (
                1.0 - self.b + self.b * length / (self._avg_len or 1.0)
            )
            score += idf * (frequency * (self.k1 + 1.0)) / denominator
        return score

    def search(self, query: str, top_k: int = 4) -> List[Hit]:
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        scores: List[Tuple[int, float]] = []
        for index in range(len(self._doc_tokens)):
            score = self._score(index, terms)
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda pair: pair[1], reverse=True)
        return [Hit(chunk=self.chunks[i], score=round(score, 4)) for i, score in scores[:top_k]]

    def restricted(self, chunks: Sequence[Chunk], query: str) -> List[Hit]:
        """BM25 over a subset of the indexed chunks, keeping the corpus-wide IDF.

        Used by the hybrid retriever to rerank a vector candidate pool. Chunks with no
        query term are returned with score 0 so the caller still sees the whole pool.
        """
        wanted = {chunk.chunk_id for chunk in chunks}
        terms = tokenize(query)
        hits: List[Hit] = []
        for index, chunk in enumerate(self.chunks):
            if chunk.chunk_id not in wanted:
                continue
            hits.append(Hit(chunk=chunk, score=round(self._score(index, terms), 4)))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return hits
