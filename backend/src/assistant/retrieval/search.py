"""What every vector store returns, and the protocol they share (spec §7)."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from assistant.retrieval.ingest import Chunk
from assistant.security.auth import User


class SearchHit(BaseModel):
    chunk: Chunk
    score: float  # rerank score after reranking; the store's own score before
    retrieval_score: float | None = None  # the hybrid (or BM25) score that found it


class SearchResult(BaseModel):
    hits: list[SearchHit]
    namespaces: list[str]  # the namespaces that were searched
    degraded: bool = False  # True when the fallback answered (BE-10)


class Embedder(Protocol):
    def embed(
        self, texts: Sequence[str], input_type: Literal["passage", "query"]
    ) -> list[list[float]]: ...


class VectorStore(Protocol):
    """Search only ever takes the `User`, so callers can't widen the namespaces."""

    async def search(
        self,
        query: str,
        user: User,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> SearchResult: ...
