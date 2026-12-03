"""Against the real Pinecone index. Run `uv run python scripts/ingest.py --upload` first,
then `uv run pytest -m live`. Needs PINECONE_API_KEY."""

from pathlib import Path

import pytest

from assistant.config import Settings
from assistant.retrieval.hybrid import build_hybrid_search
from assistant.retrieval.ingest import ingest
from assistant.security.auth import User

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def store():
    settings = Settings()
    if settings.pinecone_api_key is None:
        pytest.skip("PINECONE_API_KEY is not set")
    return build_hybrid_search(settings, ingest(DOCS).chunks)


async def test_annual_leave_returns_the_leave_policy_in_the_top_3(store):
    result = await store.search("annual leave", User(username="viewer", role="viewer"), top_k=3)

    assert "POL-001" in [hit.chunk.doc_id for hit in result.hits]


async def test_viewer_gets_no_confidential_or_restricted_chunks(store):
    result = await store.search(
        "certificate outage root cause", User(username="viewer", role="viewer"), top_k=10
    )

    assert {hit.chunk.access_level for hit in result.hits} <= {"public", "internal"}
