import asyncio
from pathlib import Path

import pytest

from assistant.config import Settings
from assistant.retrieval.fallback_bm25 import (
    FallbackStore,
    LocalBM25Store,
    build_vector_store,
    matches_filter,
)
from assistant.retrieval.ingest import ingest
from assistant.retrieval.search import SearchHit, SearchResult
from assistant.security.auth import User

CHUNKS = ingest(Path(__file__).resolve().parents[1] / "data" / "docs").chunks


def user(role: str) -> User:
    return User(username=role, role=role)


@pytest.fixture(scope="module")
def local() -> LocalBM25Store:
    return LocalBM25Store(CHUNKS)


def doc_ids(result: SearchResult) -> list[str]:
    return [hit.chunk.doc_id for hit in result.hits]


# --- the local BM25 index


@pytest.mark.parametrize(
    ("query", "role", "doc_id"),
    [
        ("annual leave", "viewer", "POL-001"),
        ("reindex the knowledge base", "analyst", "RUN-201"),
        ("card dispute 60 days", "viewer", "POL-014"),
        ("VPN disconnect troubleshooting", "viewer", "RUN-214"),
    ],
)
async def test_keyword_query_finds_the_relevant_document_first(local, query, role, doc_id):
    result = await local.search(query, user(role), top_k=3)

    assert doc_ids(result)[0] == doc_id
    scores = [hit.score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)


async def test_top_k_is_respected(local):
    assert len((await local.search("certificate", user("admin"), top_k=2)).hits) == 2


async def test_query_with_no_known_words_gives_nothing(local):
    assert (await local.search("the of and", user("admin"))).hits == []
    assert (await local.search("zzqx", user("admin"))).hits == []


# --- namespace filtering still applies


@pytest.mark.parametrize("role", ["viewer", "analyst", "admin"])
async def test_only_the_users_namespaces_are_returned(local, role):
    from assistant.security.rbac import ROLE_NAMESPACES

    result = await local.search("certificate outage audit log failover", user(role), top_k=50)

    assert result.namespaces == list(ROLE_NAMESPACES[role])
    assert {hit.chunk.access_level for hit in result.hits} <= set(ROLE_NAMESPACES[role])


async def test_restricted_incident_is_hidden_from_viewer_but_found_by_admin(local):
    query = "unauthorised access attempt admin console"

    viewer = await local.search(query, user("viewer"), top_k=10)
    admin = await local.search(query, user("admin"), top_k=3)

    assert "INC-2131" not in doc_ids(viewer)
    assert "INC-2131" in doc_ids(admin)


async def test_metadata_filters_apply(local):
    filters = {"document_type": {"$eq": "incident_report"}}

    result = await local.search("certificate", user("analyst"), top_k=20, filters=filters)

    assert result.hits
    assert {hit.chunk.document_type for hit in result.hits} == {"incident_report"}


def test_empty_index_is_refused():
    with pytest.raises(ValueError):
        LocalBM25Store([])


# --- the filter language


META = {"document_type": "runbook", "access_level": "internal", "created_date": "2024-07-08"}


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (None, True),
        ({}, True),
        ({"document_type": "runbook"}, True),
        ({"document_type": "policy"}, False),
        ({"document_type": {"$eq": "runbook"}}, True),
        ({"document_type": {"$ne": "runbook"}}, False),
        ({"document_type": {"$in": ["runbook", "policy"]}}, True),
        ({"document_type": {"$nin": ["runbook"]}}, False),
        ({"created_date": {"$gte": "2024-01-01", "$lt": "2025-01-01"}}, True),
        ({"created_date": {"$gt": "2024-12-31"}}, False),
        ({"missing": {"$gt": "a"}}, False),
        ({"$and": [{"document_type": "runbook"}, {"access_level": "internal"}]}, True),
        ({"$and": [{"document_type": "runbook"}, {"access_level": "public"}]}, False),
        ({"$or": [{"document_type": "policy"}, {"access_level": "internal"}]}, True),
        ({"$or": [{"document_type": "policy"}, {"access_level": "public"}]}, False),
    ],
)
def test_matches_filter(filters, expected):
    assert matches_filter(META, filters) is expected


@pytest.mark.parametrize("filters", [{"title": {"$regex": "x"}}, {"$not": {"a": 1}}])
def test_unsupported_operators_are_refused(filters):
    with pytest.raises(ValueError):
        matches_filter(META, filters)


# --- switching to the fallback


class Primary:
    """A stand-in for the Pinecone store: answers, raises, or hangs."""

    def __init__(self, raises: Exception | None = None, delay: float = 0.0) -> None:
        self.raises = raises
        self.delay = delay
        self.calls = 0

    async def search(self, query, user, top_k=5, filters=None):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises:
            raise self.raises
        hit = SearchHit(chunk=CHUNKS[0], score=0.99)
        return SearchResult(hits=[hit], namespaces=["public", "internal"])


class CountingLocal(LocalBM25Store):
    calls = 0

    async def search(self, *args, **kwargs):
        CountingLocal.calls += 1
        return await super().search(*args, **kwargs)


@pytest.fixture
def counting_local() -> CountingLocal:
    CountingLocal.calls = 0
    return CountingLocal(CHUNKS)


async def test_successful_primary_is_not_degraded(counting_local):
    store = FallbackStore(Primary(), counting_local)

    result = await store.search("annual leave", user("viewer"))

    assert result.degraded is False
    assert result.hits[0].score == 0.99
    assert counting_local.calls == 0


@pytest.mark.parametrize(
    "error", [ConnectionError("down"), RuntimeError("Pinecone 503"), ValueError("bad reply")]
)
async def test_primary_error_uses_the_fallback_and_is_degraded(counting_local, error):
    store = FallbackStore(Primary(raises=error), counting_local)

    result = await store.search("annual leave", user("viewer"))

    assert result.degraded is True
    assert doc_ids(result)[0] == "POL-001"
    assert counting_local.calls == 1


async def test_primary_timeout_uses_the_fallback_and_is_degraded(counting_local):
    store = FallbackStore(Primary(delay=1.0), counting_local, timeout=0.05)

    result = await store.search("annual leave", user("viewer"))

    assert result.degraded is True
    assert doc_ids(result)[0] == "POL-001"


async def test_fallback_keeps_the_namespace_rule(counting_local):
    store = FallbackStore(Primary(raises=ConnectionError()), counting_local)

    result = await store.search("certificate outage audit", user("viewer"), top_k=50)

    assert {hit.chunk.access_level for hit in result.hits} <= {"public", "internal"}


async def test_fallback_is_logged(counting_local, logs):
    store = FallbackStore(Primary(raises=ConnectionError()), counting_local)

    await store.search("annual leave", user("viewer"))

    (line,) = logs.events("retrieval_fallback")
    assert line["reason"] == "error"
    assert line["error"] == "ConnectionError"


async def test_no_primary_always_uses_the_fallback(counting_local):
    result = await FallbackStore(None, counting_local).search("annual leave", user("viewer"))

    assert result.degraded is True
    assert result.hits


async def test_build_without_pinecone_key_falls_back_to_local():
    store = build_vector_store(Settings(_env_file=None), CHUNKS)

    assert store.primary is None
    result = await store.search("annual leave", user("viewer"))
    assert result.degraded is True
    assert doc_ids(result)[0] == "POL-001"


async def test_build_with_pinecone_uses_it_first(monkeypatch):
    import assistant.retrieval.hybrid as hybrid

    primary = Primary()
    monkeypatch.setattr(hybrid, "build_hybrid_search", lambda settings, chunks: primary)

    store = build_vector_store(Settings(_env_file=None, pinecone_api_key="k"), CHUNKS)
    result = await store.search("annual leave", user("viewer"))

    assert store.primary is primary
    assert result.degraded is False
