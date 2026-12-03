"""Rerank merged candidates into the final top-k (spec §7)."""

from typing import Any, Protocol

from assistant.retrieval.search import SearchHit

RERANK_MODEL = "bge-reranker-v2-m3"


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...


class ScoreReranker:
    """Keeps the retrieval order: the highest score first."""

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]


class PineconeReranker:
    """Pinecone's hosted `bge-reranker-v2-m3`; each hit's score becomes the rerank score."""

    def __init__(self, client: Any, model: str = RERANK_MODEL) -> None:
        self._inference = client.inference
        self.model = model

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        result = self._inference.rerank(
            model=self.model,
            query=query,
            documents=[{"id": hit.chunk.id, "text": hit.chunk.text} for hit in hits],
            rank_fields=["text"],
            top_n=min(top_k, len(hits)),
            return_documents=False,
            parameters={"truncate": "END"},
        )
        return [
            hits[ranked.index].model_copy(update={"score": ranked.score})
            for ranked in result.data
        ]
