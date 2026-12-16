"""Pluggable embedders: OpenAI by default, a deterministic local fallback for offline runs.

The local embedder is not a semantic model. It hashes each token into a fixed-width vector
so that two chunks sharing vocabulary land near each other, which is enough to exercise the
pgvector path — SQL, hybrid ranking, citation guard — with no network and no API key.
Production retrieval should set ``OPENAI_API_KEY`` and use ``openai``.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from typing import List, Protocol, Sequence

from .retrieval import tokenize


class EmbeddingUnavailable(RuntimeError):
    """Raised when the requested embedder cannot run (missing key or package)."""


class Embedder(Protocol):
    name: str
    dimensions: int

    def embed(self, texts: Sequence[str]) -> List[List[float]]:  # pragma: no cover - interface
        ...


@dataclass(frozen=True)
class LocalHashEmbedder:
    """Deterministic hashed embeddings: same text in, same vector out, every machine.

    Each token is spread over ``dimensions / 16`` slots by its SHA-256 digest with a ±1 sign,
    then the vector is L2-normalised. The result is a bag-of-tokens embedding, so cosine
    similarity is a lexical overlap score — it will not resolve synonyms, and the README
    says so.
    """

    dimensions: int = 256
    name: str = "local-hash"

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if self.dimensions < 16 or self.dimensions % 16:
            raise ValueError("dimensions must be a positive multiple of 16")
        slots = self.dimensions // 16
        vectors: List[List[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in tokenize(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                for step in range(0, 16, 2):
                    index = int.from_bytes(digest[step : step + 2], "big") % self.dimensions
                    sign = 1.0 if digest[step + 1] & 1 else -1.0
                    vector[index] += sign
            norm = math.sqrt(sum(component * component for component in vector))
            if norm:
                vector = [component / norm for component in vector]
            vectors.append(vector)
        return vectors


def openai_embedder(model: str = "text-embedding-3-small") -> Embedder:
    """Build the OpenAI embedder, importing the SDK lazily and failing loudly."""
    try:
        import openai  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise EmbeddingUnavailable(
            "the 'openai' package is required for --embedder openai. "
            "Install it with: pip install 'rag-citations-demo[openai]' or pip install openai"
        ) from exc

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise EmbeddingUnavailable("OPENAI_API_KEY is not set; cannot use the OpenAI embedder")

    client = openai.OpenAI(api_key=api_key)

    class _OpenAIEmbedder:
        name = f"openai:{model}"
        dimensions = 1536

        def embed(self, texts: Sequence[str]) -> List[List[float]]:
            response = client.embeddings.create(model=model, input=list(texts))
            return [list(map(float, item.embedding)) for item in response.data]

    return _OpenAIEmbedder()


def make_embedder(kind: str) -> Embedder:
    if kind == "local":
        return LocalHashEmbedder()
    if kind == "openai":
        return openai_embedder()
    raise ValueError(f"unknown embedder: {kind}")
