"""Local BM25 search, and switching to it when Pinecone fails (spec §7, §11).

`LocalBM25Store` searches the same chunks in memory, with the same namespace
rule as Pinecone. `FallbackStore` tries the primary store first; if it raises
or times out, it answers from the local index and marks the result `degraded`.
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import structlog
from rank_bm25 import BM25Okapi

from assistant.config import Settings
from assistant.resilience import Health, InjectedFault, call_with_retries
from assistant.retrieval.bm25 import tokenize
from assistant.retrieval.ingest import Chunk
from assistant.retrieval.search import SearchHit, SearchResult, VectorStore
from assistant.security.auth import User
from assistant.security.rbac import namespaces_for

PRIMARY_TIMEOUT_SECONDS = 5.0  # for the primary search, retries included
PRIMARY_ATTEMPTS = 2

log = structlog.get_logger(__name__)

_COMPARISONS: dict[str, Callable[[Any, Any], bool]] = {
    "$eq": lambda value, target: value == target,
    "$ne": lambda value, target: value != target,
    "$in": lambda value, target: value in target,
    "$nin": lambda value, target: value not in target,
    "$gt": lambda value, target: value is not None and value > target,
    "$gte": lambda value, target: value is not None and value >= target,
    "$lt": lambda value, target: value is not None and value < target,
    "$lte": lambda value, target: value is not None and value <= target,
}


def matches_filter(metadata: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    """Pinecone's metadata filter language, for the operators the agents use.

    Supports `{field: value}`, `{field: {"$eq" | "$ne" | "$in" | "$nin" | "$gt" | "$gte"
    | "$lt" | "$lte": target}}`, and `$and` / `$or` lists. Anything else raises
    ValueError, so a filter is never silently ignored.
    """
    for key, condition in (filters or {}).items():
        if key == "$and":
            if not all(matches_filter(metadata, part) for part in condition):
                return False
        elif key == "$or":
            if not any(matches_filter(metadata, part) for part in condition):
                return False
        elif key.startswith("$"):
            raise ValueError(f"unsupported filter operator {key!r}")
        elif isinstance(condition, Mapping):
            for operator, target in condition.items():
                compare = _COMPARISONS.get(operator)
                if compare is None:
                    raise ValueError(f"unsupported filter operator {operator!r}")
                if not compare(metadata.get(key), target):
                    return False
        elif metadata.get(key) != condition:
            return False
    return True


class LocalBM25Store:
    """Implements `VectorStore` in memory over the same chunks that are in Pinecone."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("the fallback index needs at least one chunk")
        self.chunks = list(chunks)
        self._metadata = [chunk.vector_metadata() for chunk in self.chunks]
        self._bm25 = BM25Okapi([tokenize(chunk.text) for chunk in self.chunks])

    async def search(
        self,
        query: str,
        user: User,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> SearchResult:
        namespaces = list(namespaces_for(user))
        tokens = tokenize(query)
        scores = self._bm25.get_scores(tokens) if tokens else [0.0] * len(self.chunks)
        ranked = sorted(
            (
                (float(score), chunk)
                for score, chunk, meta in zip(scores, self.chunks, self._metadata, strict=True)
                if score > 0
                and chunk.access_level in namespaces
                and matches_filter(meta, filters)
            ),
            key=lambda pair: pair[0],
            reverse=True,
        )
        hits = [
            SearchHit(chunk=chunk, score=score, retrieval_score=score)
            for score, chunk in ranked[:top_k]
        ]
        return SearchResult(hits=hits, namespaces=namespaces)


class FallbackStore:
    """Implements `VectorStore`: the primary store, or the local index when it fails.

    With no primary (Pinecone not configured), every search uses the local index
    and is marked degraded. A transient primary failure is retried once within the
    timeout. `fault` (`FAULT_PINECONE`) makes every primary search fail, and each
    outcome is reported to `health` as `pinecone`.
    """

    def __init__(
        self,
        primary: VectorStore | None,
        fallback: LocalBM25Store,
        timeout: float = PRIMARY_TIMEOUT_SECONDS,
        fault: bool = False,
        health: Health | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.timeout = timeout
        self.fault = fault
        self.health = health

    async def _primary_search(self, *args: Any) -> SearchResult:
        assert self.primary is not None
        if self.fault:
            raise InjectedFault("FAULT_PINECONE")
        return await self.primary.search(*args)

    async def search(
        self,
        query: str,
        user: User,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> SearchResult:
        if self.primary is not None:
            async def search() -> SearchResult:
                return await self._primary_search(query, user, top_k, filters)

            try:
                result = await asyncio.wait_for(
                    call_with_retries("pinecone", search, PRIMARY_ATTEMPTS), self.timeout
                )
            except TimeoutError as exc:
                log.warning("retrieval_fallback", reason="timeout", timeout=self.timeout)
                self._report(exc)
            except Exception as exc:  # any Pinecone, network or SDK failure
                log.warning("retrieval_fallback", reason="error", error=type(exc).__name__)
                self._report(exc)
            else:
                self._report(None)
                return result.model_copy(update={"degraded": False})
        result = await self.fallback.search(query, user, top_k, filters)
        return result.model_copy(update={"degraded": True})

    def _report(self, exc: BaseException | None) -> None:
        if self.health is None:
            return
        if exc is None:
            self.health.ok("pinecone")
        else:
            self.health.failed("pinecone", exc)

    def rebuild_local(self, chunks: Sequence[Chunk], namespaces: Sequence[str]) -> list[Chunk]:
        """Swap in `chunks` for these namespaces in the local index; others are kept.

        Returns the new index's chunks. Pinecone isn't touched (scripts/ingest.py).
        """
        wanted = set(namespaces)
        kept = [chunk for chunk in self.fallback.chunks if chunk.access_level not in wanted]
        fresh = [chunk for chunk in chunks if chunk.access_level in wanted]
        self.fallback = LocalBM25Store(kept + fresh)
        log.info("local_index_rebuilt", namespaces=sorted(wanted), chunks=len(fresh))
        return self.fallback.chunks


def build_vector_store(
    settings: Settings, chunks: Sequence[Chunk], health: Health | None = None
) -> FallbackStore:
    """Pinecone with the local fallback; the local index alone if Pinecone can't be set up."""
    from assistant.retrieval.hybrid import build_hybrid_search

    primary: VectorStore | None
    try:
        primary = build_hybrid_search(settings, chunks)
    except Exception as exc:  # no API key, or Pinecone unreachable at startup
        log.warning("pinecone_unavailable", error=type(exc).__name__, detail=str(exc))
        if health is not None:
            health.failed("pinecone", exc)  # stays `not_configured` without a key
        primary = None
    else:
        if health is not None:
            health.ok("pinecone")
    return FallbackStore(
        primary, LocalBM25Store(chunks), fault=settings.fault_pinecone, health=health
    )
