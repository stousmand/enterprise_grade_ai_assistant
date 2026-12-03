import sys
from pathlib import Path

import pytest
from fake_pinecone import FakeInference, FakePinecone, embed_text

from assistant.config import Settings
from assistant.errors import NotConfiguredError, VectorStoreError
from assistant.retrieval import hybrid
from assistant.retrieval.bm25 import BM25Encoder, SparseVector
from assistant.retrieval.hybrid import HybridSearch, build_hybrid_search, hybrid_scale, merge_hits
from assistant.retrieval.ingest import ingest
from assistant.retrieval.pinecone_store import (
    EMBED_BATCH,
    PineconeEmbedder,
    PineconeIndex,
    ensure_index,
    open_index,
    upload,
)
from assistant.retrieval.rerank import PineconeReranker, ScoreReranker
from assistant.retrieval.search import SearchHit
from assistant.security.auth import User
from assistant.security.rbac import ROLE_NAMESPACES

BACKEND = Path(__file__).resolve().parents[1]
CHUNKS = ingest(BACKEND / "data" / "docs").chunks
sys.path.insert(0, str(BACKEND / "scripts"))
import ingest as ingest_script  # noqa: E402


def user(role: str) -> User:
    return User(username=role, role=role)


def build(alpha: float = 0.6, chunks=CHUNKS) -> tuple[HybridSearch, FakePinecone]:
    """A HybridSearch over the real corpus, uploaded into a fake Pinecone."""
    client = FakePinecone()
    index = PineconeIndex(client.index)
    encoder = BM25Encoder().fit(chunk.text for chunk in chunks)
    upload(chunks, index, PineconeEmbedder(client), encoder)
    search = HybridSearch(index, PineconeEmbedder(client), encoder, PineconeReranker(client), alpha)
    client.index.queries.clear()
    return search, client


# --- alpha scaling


def test_alpha_one_keeps_only_dense():
    dense, sparse = hybrid_scale([0.5, 2.0], SparseVector(indices=[1, 2], values=[0.3, 0.7]), 1)

    assert dense == [0.5, 2.0]
    assert sparse.values == [0.0, 0.0]


def test_alpha_zero_keeps_only_sparse():
    dense, sparse = hybrid_scale([0.5, 2.0], SparseVector(indices=[1, 2], values=[0.3, 0.7]), 0)

    assert dense == [0.0, 0.0]
    assert sparse.values == [0.3, 0.7]


def test_alpha_weights_both_sides():
    dense, sparse = hybrid_scale([1.0], SparseVector(indices=[7], values=[1.0]), 0.6)

    assert dense == [0.6]
    assert sparse.values == [pytest.approx(0.4)]
    assert sparse.indices == [7]


@pytest.mark.parametrize("alpha", [-0.1, 1.5])
def test_alpha_out_of_range_is_refused(alpha):
    with pytest.raises(ValueError):
        hybrid_scale([1.0], SparseVector(indices=[], values=[]), alpha)
    with pytest.raises(ValueError):
        build(alpha=alpha, chunks=CHUNKS[:2])


@pytest.mark.parametrize("alpha", [0.0, 1.0])
async def test_search_sends_the_scaled_vectors(alpha):
    search, client = build(alpha)

    await search.search("annual leave", user("viewer"))

    query = client.index.queries[0]
    if alpha == 0:
        assert not any(query["vector"])
        assert any(query["sparse_vector"]["values"])
    else:
        assert query["vector"] == embed_text("annual leave")
        assert not any(query["sparse_vector"]["values"])


# --- namespaces


@pytest.mark.parametrize("role", ["viewer", "analyst", "admin"])
async def test_only_the_users_namespaces_are_queried(role):
    search, client = build()

    result = await search.search("incident root cause", user(role))

    queried = sorted(q["namespace"] for q in client.index.queries)
    assert queried == sorted(ROLE_NAMESPACES[role])
    assert result.namespaces == list(ROLE_NAMESPACES[role])


async def test_viewer_never_queries_or_sees_confidential_or_restricted():
    search, client = build()

    result = await search.search("certificate outage audit log", user("viewer"), top_k=20)

    assert {q["namespace"] for q in client.index.queries} <= {"public", "internal"}
    assert result.hits
    assert {hit.chunk.access_level for hit in result.hits} <= {"public", "internal"}


async def test_a_chunk_in_the_wrong_namespace_is_still_dropped():
    search, client = build(chunks=CHUNKS)
    restricted = next(c for c in CHUNKS if c.access_level == "restricted")
    misplaced = client.index.vectors["restricted"][restricted.id]
    client.index.vectors["internal"][restricted.id] = misplaced  # stored where viewers can see

    result = await search.search(restricted.text, user("viewer"), top_k=50)

    assert restricted.id not in {hit.chunk.id for hit in result.hits}


# --- merge, rerank, filters


async def test_results_from_several_namespaces_merge_into_one_top_k():
    search, client = build()

    result = await search.search("certificate expired outage", user("admin"), top_k=4)

    assert len(result.hits) == 4
    assert len({hit.chunk.access_level for hit in result.hits}) > 1
    scores = [hit.score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)
    (rerank,) = client.inference.rerank_calls
    assert rerank["model"] == "bge-reranker-v2-m3"
    assert rerank["top_n"] == 4
    assert len(rerank["documents"]) > 4


async def test_annual_leave_finds_the_leave_policy():
    search, _ = build()

    result = await search.search("annual leave", user("viewer"), top_k=3)

    assert "POL-001" in [hit.chunk.doc_id for hit in result.hits]


async def test_metadata_filters_are_passed_through():
    search, client = build()
    filters = {"document_type": {"$eq": "incident_report"}}

    result = await search.search("outage", user("analyst"), filters=filters)

    assert all(q["filter"] == filters for q in client.index.queries)
    assert result.hits
    assert {hit.chunk.document_type for hit in result.hits} == {"incident_report"}


async def test_no_matches_gives_no_hits_and_no_rerank_call():
    search, client = build()

    result = await search.search("anything", user("viewer"), filters={"doc_id": "NOPE"})

    assert result.hits == []
    assert client.inference.rerank_calls == []
    assert result.degraded is False


def hit(doc_id: str, score: float, chunk_index: int = 0) -> SearchHit:
    chunk = CHUNKS[0].model_copy(update={"doc_id": doc_id, "chunk_index": chunk_index})
    return SearchHit(chunk=chunk, score=score)


def test_merge_hits_keeps_the_best_score_per_chunk():
    merged = merge_hits([[hit("A", 0.2), hit("B", 0.9)], [hit("A", 0.5), hit("C", 0.1)]])

    assert [(h.chunk.doc_id, h.score) for h in merged] == [("B", 0.9), ("A", 0.5), ("C", 0.1)]


def test_score_reranker_sorts_and_cuts():
    hits = [hit("A", 0.1), hit("B", 0.9), hit("C", 0.5)]

    assert [h.chunk.doc_id for h in ScoreReranker().rerank("q", hits, 2)] == ["B", "C"]


def test_pinecone_reranker_maps_scores_back_to_hits():
    reranker = PineconeReranker(FakePinecone())
    hits = [
        hit("A", 0.9).model_copy(update={"chunk": CHUNKS[0].model_copy(update={"text": "cat"})}),
        hit("B", 0.1).model_copy(
            update={"chunk": CHUNKS[1].model_copy(update={"text": "leave leave"})}
        ),
    ]

    ranked = reranker.rerank("annual leave", hits, 1)

    assert [h.chunk.text for h in ranked] == ["leave leave"]
    assert ranked[0].score == 2.0


# --- Pinecone wrappers


def test_upsert_puts_each_chunk_in_its_access_level_namespace():
    client = FakePinecone()

    encoder = BM25Encoder().fit(c.text for c in CHUNKS)

    counts = upload(CHUNKS, PineconeIndex(client.index), PineconeEmbedder(client), encoder)

    for namespace, vectors in client.index.vectors.items():
        assert {v["metadata"]["access_level"] for v in vectors.values()} == {namespace}
    assert sum(counts.values()) == len(CHUNKS)
    stored = client.index.vectors["public"]["POL-014#0"]
    assert stored["metadata"]["text"]
    assert stored["metadata"]["created_date"] == "2025-03-01"
    assert stored["sparse_values"]["indices"]
    assert all(call["show_progress"] is False for call in client.index.upserts)


def test_embedder_batches_and_sets_the_input_type():
    inference = FakeInference()
    embedder = PineconeEmbedder(type("Client", (), {"inference": inference})())

    vectors = embedder.embed(["text"] * (EMBED_BATCH + 5), "passage")

    assert len(vectors) == EMBED_BATCH + 5
    assert [len(c["inputs"]) for c in inference.embed_calls] == [EMBED_BATCH, 5]
    assert inference.embed_calls[0]["model"] == "llama-text-embed-v2"
    assert inference.embed_calls[0]["parameters"]["input_type"] == "passage"


def test_ensure_index_creates_a_dotproduct_index_once():
    client = FakePinecone()

    ensure_index(client, "bank-kb")
    ensure_index(client, "bank-kb")

    (created,) = client.created
    assert created["name"] == "bank-kb"
    assert (created["dimension"], created["metric"]) == (1024, "dotproduct")


def test_open_index_never_creates_one():
    client = FakePinecone()

    with pytest.raises(VectorStoreError, match="doesn't exist"):
        open_index(client, "bank-kb")
    assert client.created == []


def test_open_index_refuses_an_empty_index():
    client = FakePinecone(indexes={"bank-kb"})

    with pytest.raises(VectorStoreError, match="empty"):
        open_index(client, "bank-kb")


def test_build_uses_an_existing_index_without_creating(monkeypatch):
    client = FakePinecone(indexes={"bank-kb"})
    client.index.upsert(vectors=[{"id": "a", "values": [0.0], "metadata": {}}], namespace="public")
    monkeypatch.setattr(hybrid, "pinecone_client", lambda settings: client)

    build_hybrid_search(Settings(_env_file=None, pinecone_api_key="k"), CHUNKS)

    assert client.created == []


def test_build_with_a_missing_index_fails_without_creating(monkeypatch):
    client = FakePinecone()
    monkeypatch.setattr(hybrid, "pinecone_client", lambda settings: client)

    with pytest.raises(VectorStoreError):
        build_hybrid_search(Settings(_env_file=None, pinecone_api_key="k"), CHUNKS)
    assert client.created == []


def test_build_without_an_api_key_is_not_configured():
    with pytest.raises(NotConfiguredError):
        build_hybrid_search(Settings(_env_file=None), CHUNKS)


# --- scripts/ingest.py --upload


def test_upload_flag_without_a_key_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ingest_script, "get_settings", lambda: Settings(_env_file=None))

    assert ingest_script.main(["--out", str(tmp_path), "--upload"]) == 1

    assert "PINECONE_API_KEY" in capsys.readouterr().err


def test_upload_flag_upserts_every_chunk(tmp_path, monkeypatch, capsys):
    client = FakePinecone()
    settings = Settings(_env_file=None, pinecone_api_key="test", pinecone_index="test-kb")
    monkeypatch.setattr(ingest_script, "get_settings", lambda: settings)
    monkeypatch.setattr(ingest_script, "pinecone_client", lambda _: client)

    assert ingest_script.main(["--out", str(tmp_path), "--upload"]) == 0

    assert sum(len(v) for v in client.index.vectors.values()) == len(CHUNKS)
    assert client.created[0]["name"] == "test-kb"
    assert "Uploaded to Pinecone index 'test-kb'" in capsys.readouterr().out
