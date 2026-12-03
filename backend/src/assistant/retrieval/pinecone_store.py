"""Pinecone: embeddings, the hybrid index, and uploading chunks (spec §7).

Every class takes the Pinecone client (or index) it wraps, so tests pass fakes.
Each chunk goes to the namespace named after its `access_level`.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import structlog

from assistant.config import Settings
from assistant.errors import NotConfiguredError, VectorStoreError
from assistant.retrieval.bm25 import BM25Encoder, SparseVector
from assistant.retrieval.ingest import Chunk
from assistant.retrieval.search import Embedder, SearchHit

EMBED_MODEL = "llama-text-embed-v2"
DIMENSION = 1024
METRIC = "dotproduct"  # hybrid (dense + sparse) queries need dotproduct
CLOUD, REGION = "aws", "us-east-1"
EMBED_BATCH = 96  # the most inputs llama-text-embed-v2 takes per request
UPSERT_BATCH = 100

log = structlog.get_logger(__name__)


class PineconeEmbedder:
    def __init__(self, client: Any, model: str = EMBED_MODEL) -> None:
        self._inference = client.inference
        self.model = model

    def embed(
        self, texts: Sequence[str], input_type: Literal["passage", "query"]
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            result = self._inference.embed(
                model=self.model,
                inputs=list(texts[start : start + EMBED_BATCH]),
                parameters={"input_type": input_type, "truncate": "END"},
            )
            vectors.extend(list(item.values) for item in result)
        return vectors


def _sparse_payload(sparse: SparseVector) -> dict[str, list] | None:
    return None if sparse.is_empty() else sparse.model_dump()


class PineconeIndex:
    """One Pinecone index; namespaces are the access levels."""

    def __init__(self, index: Any) -> None:
        self._index = index

    def query(
        self,
        dense: list[float],
        sparse: SparseVector,
        namespace: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchHit]:
        response = self._index.query(
            vector=dense,
            sparse_vector=_sparse_payload(sparse),
            namespace=namespace,
            top_k=top_k,
            filter=dict(filters) if filters else None,
            include_metadata=True,
        )
        hits = []
        for match in response.matches:
            chunk = Chunk.model_validate(match.metadata)
            hits.append(SearchHit(chunk=chunk, score=match.score, retrieval_score=match.score))
        return hits

    def upsert(
        self, chunks: Sequence[Chunk], dense: Sequence[list[float]], sparse: Sequence[SparseVector]
    ) -> dict[str, int]:
        """Upsert each chunk to its access level's namespace; returns counts per namespace."""
        by_namespace: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for chunk, values, sparse_values in zip(chunks, dense, sparse, strict=True):
            vector: dict[str, Any] = {
                "id": chunk.id,
                "values": values,
                "metadata": chunk.vector_metadata(),
            }
            if payload := _sparse_payload(sparse_values):
                vector["sparse_values"] = payload
            by_namespace[chunk.namespace].append(vector)
        for namespace, vectors in by_namespace.items():
            self._index.upsert(
                vectors=vectors, namespace=namespace, batch_size=UPSERT_BATCH, show_progress=False
            )
            log.info("pinecone_upserted", namespace=namespace, vectors=len(vectors))
        return {namespace: len(vectors) for namespace, vectors in by_namespace.items()}


def pinecone_client(settings: Settings) -> Any:
    if settings.pinecone_api_key is None:
        raise NotConfiguredError("PINECONE_API_KEY is not set.")
    from pinecone import Pinecone

    return Pinecone(api_key=settings.pinecone_api_key.get_secret_value())


def open_index(client: Any, name: str) -> Any:
    """The named index for querying. Never creates anything.

    Raises `VectorStoreError` if the index is missing or empty, so a server
    started before `scripts/ingest.py --upload` uses the local fallback instead of
    answering from an empty index.
    """
    if not client.has_index(name):
        raise VectorStoreError(f"Pinecone index {name!r} doesn't exist; run ingest.py --upload.")
    index = client.Index(name=name)
    stats = index.describe_index_stats()
    count = getattr(stats, "total_vector_count", None)
    if count is None and isinstance(stats, dict):
        count = stats.get("total_vector_count")
    if not count:
        raise VectorStoreError(f"Pinecone index {name!r} is empty; run ingest.py --upload.")
    return index


def ensure_index(client: Any, name: str) -> Any:
    """The named index, created first (dotproduct, serverless) if it doesn't exist."""
    if not client.has_index(name):
        from pinecone import ServerlessSpec

        log.info("pinecone_index_created", index=name, dimension=DIMENSION, metric=METRIC)
        client.create_index(
            name=name,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )
    return client.Index(name=name)


def upload(
    chunks: Sequence[Chunk], index: PineconeIndex, embedder: Embedder, encoder: BM25Encoder
) -> dict[str, int]:
    """Embed and BM25-encode the chunks, then upsert them. `encoder` must be fitted."""
    texts = [chunk.text for chunk in chunks]
    dense = embedder.embed(texts, "passage")
    sparse = [encoder.encode_document(text) for text in texts]
    return index.upsert(chunks, dense, sparse)
