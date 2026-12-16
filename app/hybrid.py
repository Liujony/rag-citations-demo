"""Hybrid retrieval: pgvector for the candidate pool, BM25 to rerank it.

The vector search is recall (it finds chunks the lexical query would miss); BM25 is
precision (it prefers exact term matches inside that pool). The two ranked lists are
combined with reciprocal-rank fusion, which needs no score calibration between a cosine
distance and a BM25 score.

Every returned :class:`Hit` looks exactly like a BM25 hit — same ``Chunk``, same ``score``
field — so ``extractive_answer`` and the LLM answerers consume them without changes.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .chunking import Chunk
from .embeddings import Embedder
from .retrieval import BM25Index, Hit
from .vector_store import VectorStore

RRF_K = 60  # standard constant from Cormack et al. (2009)
POOL_MULTIPLIER = 3  # vector pool size = top_k * this


class HybridRetriever:
    """pgvector candidates, BM25 rerank, fused by reciprocal rank."""

    mode = "pgvector"

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        store: VectorStore,
        document_id: str,
        pool_multiplier: int = POOL_MULTIPLIER,
        rrf_k: int = RRF_K,
    ):
        if not chunks:
            raise ValueError("cannot build a hybrid index without chunks")
        self.chunks = list(chunks)
        self.embedder = embedder
        self.store = store
        self.document_id = document_id
        self.pool_multiplier = max(1, pool_multiplier)
        self.rrf_k = rrf_k
        self.bm25 = BM25Index(chunks)
        self._by_id: Dict[str, Chunk] = {chunk.chunk_id: chunk for chunk in chunks}

        vectors = embedder.embed([chunk.text for chunk in chunks])
        store.add(
            document_id,
            [chunk.chunk_id for chunk in chunks],
            [chunk.page for chunk in chunks],
            vectors,
        )

    def search(self, query: str, top_k: int = 4) -> List[Hit]:
        pool_size = max(top_k * self.pool_multiplier, top_k + 1)
        query_vector = self.embedder.embed([query])[0]
        vector_hits = self.store.search(self.document_id, query_vector, pool_size)

        # BM25 over the same candidate ids, so both lists describe the same pool.
        candidate_ids = [hit.chunk_id for hit in vector_hits]
        candidates = [self._by_id[cid] for cid in candidate_ids if cid in self._by_id]
        if not candidates:
            return []
        lexical = self.bm25.restricted(candidates, query)
        lexical_scores = {hit.chunk.chunk_id: hit.score for hit in lexical}
        lexical_ranked = sorted(
            candidate_ids, key=lambda cid: (-lexical_scores.get(cid, 0.0), cid)
        )

        fused: Dict[str, float] = {}
        for rank, chunk_id in enumerate(candidate_ids):  # vector order = distance order
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, chunk_id in enumerate(lexical_ranked):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ordered = sorted(candidate_ids, key=lambda cid: (-fused[cid], cid))
        # Order is the fused (vector + BM25) rank; the score a Hit carries is the BM25
        # rerank score, because that is what extractive_answer's min_score gate and the
        # UI's "score" label were calibrated against. RRF values are ~1/60 and would make
        # every answer look unsupported.
        return [
            Hit(chunk=self._by_id[cid], score=lexical_scores.get(cid, 0.0))
            for cid in ordered[:top_k]
        ]
