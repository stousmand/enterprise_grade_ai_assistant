"""Hybrid dense + BM25 search over a user's namespaces, then rerank (spec §7)."""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import structlog

from assistant.config import Settings
from assistant.retrieval.bm25 import BM25Encoder, SparseVector
from assistant.retrieval.ingest import Chunk
from assistant.retrieval.pinecone_store import (
    PineconeEmbedder,
    PineconeIndex,
    open_index,
    pinecone_client,
)
from assistant.retrieval.rerank import PineconeReranker, Reranker
from assistant.retrieval.search import Embedder, SearchHit, SearchResult
from assistant.security.auth import User
from assistant.security.rbac import namespaces_for

log = structlog.get_logger(__name__)

CANDIDATES_PER_NAMESPACE = 20


class NamespaceIndex(Protocol):
    def query(
        self,
        dense: list[float],
        sparse: SparseVector,
        namespace: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchHit]: ...


def hybrid_scale(
    dense: list[float], sparse: SparseVector, alpha: float
) -> tuple[list[float], SparseVector]:
    """Weight dense by alpha and sparse by 1 - alpha: 1 is dense only, 0 is sparse only."""
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    return [value * alpha for value in dense], sparse.scaled(1 - alpha)


def merge_hits(results: Sequence[list[SearchHit]]) -> list[SearchHit]:
    """One list across namespaces, best first; a chunk found twice keeps its best score."""
    best: dict[str, SearchHit] = {}
    for hits in results:
        for hit in hits:
            current = best.get(hit.chunk.id)
            if current is None or hit.score > current.score:
                best[hit.chunk.id] = hit
    return sorted(best.values(), key=lambda hit: hit.score, reverse=True)


class HybridSearch:
    """Implements `VectorStore` over a Pinecone-like index."""

    def __init__(
        self,
        index: NamespaceIndex,
        embedder: Embedder,
        encoder: BM25Encoder,
        reranker: Reranker,
        alpha: float,
        candidates_per_namespace: int = CANDIDATES_PER_NAMESPACE,
    ) -> None:
        hybrid_scale([], SparseVector(indices=[], values=[]), alpha)  # validate alpha early
        self.index = index
        self.embedder = embedder
        self.encoder = encoder
        self.reranker = reranker
        self.alpha = alpha
        self.candidates_per_namespace = candidates_per_namespace

    async def search(
        self,
        query: str,
        user: User,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> SearchResult:
        namespaces = list(namespaces_for(user))
        (dense,) = await asyncio.to_thread(self.embedder.embed, [query], "query")
        dense, sparse = hybrid_scale(dense, self.encoder.encode_query(query), self.alpha)
        per_namespace = await asyncio.gather(
            *(
                asyncio.to_thread(
                    self.index.query, dense, sparse, ns, self.candidates_per_namespace, filters
                )
                for ns in namespaces
            )
        )
        candidates = merge_hits(per_namespace)
        # Defence in depth: never return a chunk the user's role can't read, even if
        # it was stored in the wrong namespace.
        allowed = [hit for hit in candidates if hit.chunk.access_level in namespaces]
        if len(allowed) < len(candidates):
            log.warning("retrieval_dropped_hits", dropped=len(candidates) - len(allowed))
        hits = await asyncio.to_thread(self.reranker.rerank, query, allowed, top_k)
        log.info("retrieval_done", namespaces=namespaces, candidates=len(allowed), hits=len(hits))
        return SearchResult(hits=hits, namespaces=namespaces)


def build_hybrid_search(settings: Settings, chunks: Sequence[Chunk]) -> HybridSearch:
    """The Pinecone-backed store. BM25 is fitted on `chunks`, the same corpus that was uploaded.

    The index must already exist and hold vectors: starting the API never
    creates Pinecone resources (only `scripts/ingest.py --upload` does).
    """
    client = pinecone_client(settings)
    return HybridSearch(
        index=PineconeIndex(open_index(client, settings.pinecone_index)),
        embedder=PineconeEmbedder(client),
        encoder=BM25Encoder().fit(chunk.text for chunk in chunks),
        reranker=PineconeReranker(client),
        alpha=settings.hybrid_alpha,
    )
