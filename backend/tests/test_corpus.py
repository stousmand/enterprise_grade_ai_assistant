"""The mock bank corpus in data/docs (BE-7)."""

import re
from collections import Counter
from datetime import date
from pathlib import Path

import frontmatter
import pytest

BACKEND = Path(__file__).resolve().parents[1]
DOCS = BACKEND / "data" / "docs"
FRONTEND_SPEC = BACKEND.parent / "frontend" / "frontend.md"

REQUIRED = ("doc_id", "title", "department", "document_type", "access_level", "created_date")
ACCESS_LEVELS = ("public", "internal", "confidential", "restricted")
# Each folder holds one document type.
FOLDER_TYPES = {
    "policies": "policy",
    "architecture": "architecture",
    "runbooks": "runbook",
    "incidents": "incident_report",
    "product": "product_spec",
    "meetings": "meeting_notes",
}

PATHS = sorted(DOCS.rglob("*.md"))
POSTS = {path: frontmatter.load(path) for path in PATHS}


def rel(path: Path) -> str:
    return str(path.relative_to(DOCS))


def demo_keywords() -> list[str]:
    """The quoted keywords in frontend.md §8's scenario table."""
    section = FRONTEND_SPEC.read_text().split("## 8. Running", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith('| "')]
    return [keyword for row in rows for keyword in re.findall(r'"([^"]+)"', row.split("|")[1])]


def test_corpus_has_about_30_documents():
    assert 28 <= len(PATHS) <= 40


@pytest.mark.parametrize("path", PATHS, ids=rel)
def test_front_matter_has_every_required_field(path):
    meta = POSTS[path].metadata

    missing = [field for field in REQUIRED if not meta.get(field)]
    assert not missing, f"{rel(path)} is missing {missing}"
    assert meta["access_level"] in ACCESS_LEVELS
    assert isinstance(meta["created_date"], date)
    assert meta["document_type"] == FOLDER_TYPES[path.parent.name]
    assert POSTS[path].content.strip(), "empty body"


@pytest.mark.parametrize("path", PATHS, ids=rel)
def test_title_matches_the_first_heading(path):
    first_heading = re.search(r"^# (.+)$", POSTS[path].content, re.MULTILINE)

    assert first_heading and first_heading.group(1).strip() == POSTS[path].metadata["title"]


def test_doc_ids_are_unique():
    ids = Counter(post.metadata["doc_id"] for post in POSTS.values())

    assert [doc_id for doc_id, count in ids.items() if count > 1] == []


def test_only_the_six_folders_exist():
    assert {path.parent.name for path in PATHS} == set(FOLDER_TYPES)
    assert all(path.parent.parent == DOCS for path in PATHS)


def test_every_type_and_access_level_is_present():
    types = Counter(post.metadata["document_type"] for post in POSTS.values())
    levels = Counter(post.metadata["access_level"] for post in POSTS.values())

    assert set(types) == set(FOLDER_TYPES.values())
    assert set(levels) == set(ACCESS_LEVELS)
    assert min(levels.values()) >= 3, levels


def test_the_frontend_demo_keywords_were_found():
    keywords = demo_keywords()

    assert len(keywords) >= 14
    assert {"reindex", "who owns", "summarize", "fallback"} <= set(keywords)


@pytest.mark.parametrize("keyword", demo_keywords())
def test_each_demo_keyword_has_a_supporting_document(keyword):
    supporting = [rel(p) for p, post in POSTS.items() if keyword in post.content.lower()]

    assert supporting, f"no document mentions {keyword!r}"


def documents(**metadata) -> list[frontmatter.Post]:
    return [
        post
        for post in POSTS.values()
        if all(post.metadata.get(key) == value for key, value in metadata.items())
    ]


def test_there_is_a_leave_policy():
    policies = documents(document_type="policy")
    (leave,) = [post for post in policies if "leave" in post["title"].lower()]

    assert "annual leave" in leave.content.lower()


def test_incidents_share_root_causes_for_rlm_to_find():
    incidents = [post.content.lower() for post in documents(document_type="incident_report")]
    themes = {
        "expired certificates": ("certificate",),
        "unrehearsed failover": ("failover",),
        "unreviewed changes": ("without review", "without the required peer review"),
    }
    counts = {
        theme: sum(any(phrase in text for phrase in phrases) for text in incidents)
        for theme, phrases in themes.items()
    }

    assert len(incidents) >= 5
    assert all(count >= 2 for count in counts.values()), counts


def test_the_frontend_mock_documents_exist():
    """The mock client cites these, so the real corpus has them too."""
    by_id = {post["doc_id"]: post for post in POSTS.values()}

    for doc_id in ("POL-014", "PRC-031", "INC-2041", "INC-2077", "INC-2102"):
        assert doc_id in by_id
    assert "60 days" in by_id["POL-014"].content
