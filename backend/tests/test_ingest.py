import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import frontmatter
import pytest

from assistant.retrieval.ingest import (
    Chunk,
    InvalidDocumentError,
    chunk_document,
    ingest,
    load_document,
)

BACKEND = Path(__file__).resolve().parents[1]
DOCS = BACKEND / "data" / "docs"
sys.path.insert(0, str(BACKEND / "scripts"))
import ingest as ingest_script  # noqa: E402

FRONT_MATTER = {
    "doc_id": "POL-900",
    "title": "Test Policy",
    "department": "Testing",
    "document_type": "policy",
    "access_level": "internal",
    "created_date": "2025-01-31",
}


def write_doc(folder: Path, name: str, body: str = "# Test\n\n## A\n\nBody.", **meta) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "\n".join(f"{key}: {value}" for key, value in {**FRONT_MATTER, **meta}.items())
    path.write_text(f"---\n{header}\n---\n\n{body}\n")
    return path


@pytest.fixture(scope="module")
def corpus():
    return ingest(DOCS)


# --- chunks and metadata


def test_chunks_carry_their_documents_metadata(tmp_path):
    write_doc(tmp_path, "policies/test.md", "# T\n\n## A\n\nOne.\n\n## B\n\nTwo.\n\n## C\n\nThree.")

    result = ingest(tmp_path)

    assert result.errors == []
    assert [c.chunk_index for c in result.chunks] == [0, 1, 2]
    for chunk in result.chunks:
        assert chunk.doc_id == "POL-900"
        assert chunk.title == "Test Policy"
        assert chunk.department == "Testing"
        assert chunk.document_type == "policy"
        assert chunk.access_level == "internal"
        assert chunk.created_date == date(2025, 1, 31)
        assert chunk.source_path == "policies/test.md"
    assert [c.id for c in result.chunks] == ["POL-900#0", "POL-900#1", "POL-900#2"]


def test_vector_metadata_has_every_spec_field_as_plain_json(tmp_path):
    chunk = ingest(Path(write_doc(tmp_path, "a.md").parent)).chunks[0]

    meta = chunk.vector_metadata()

    spec_fields = {
        "doc_id", "title", "department", "document_type",
        "access_level", "created_date", "chunk_index", "source_path",
    }
    assert spec_fields <= set(meta)
    assert meta["created_date"] == "2025-01-31"
    json.dumps(meta)


def test_corpus_chunk_indexes_are_sequential_per_document(corpus):
    by_doc: dict[str, list[int]] = {}
    for chunk in corpus.chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk.chunk_index)

    assert all(indexes == list(range(len(indexes))) for indexes in by_doc.values())


def test_corpus_ingests_cleanly(corpus):
    assert corpus.errors == []
    assert corpus.catalog.document_count == len(list(DOCS.rglob("*.md")))
    assert all(c.namespace == c.access_level for c in corpus.chunks)


def test_every_corpus_chunk_has_text(corpus):
    assert all(chunk.text.strip() for chunk in corpus.chunks)


def test_chunk_document_respects_the_limits(tmp_path):
    body = "## Long\n\n" + " ".join(f"word{n}" for n in range(2000))
    document = load_document(write_doc(tmp_path, "long.md", body), tmp_path)

    chunks = chunk_document(document, max_tokens=300, overlap_tokens=50)

    assert len(chunks) > 5
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


# --- catalog


def test_catalog_counts_match_the_corpus(corpus):
    posts = [frontmatter.load(path) for path in DOCS.rglob("*.md")]
    catalog = corpus.catalog

    assert catalog.document_count == len(posts)
    assert catalog.chunk_count == len(corpus.chunks)
    assert catalog.document_types() == dict(Counter(p["document_type"] for p in posts))
    assert catalog.departments() == dict(Counter(p["department"] for p in posts))
    assert catalog.access_levels() == dict(Counter(p["access_level"] for p in posts))
    assert catalog.chunk_counts == dict(Counter(c.doc_id for c in corpus.chunks))


def test_catalog_date_ranges(corpus):
    dates = [frontmatter.load(p)["created_date"] for p in DOCS.rglob("incidents/*.md")]

    incidents = corpus.catalog.date_range("incident_report")

    assert (incidents.earliest, incidents.latest) == (min(dates), max(dates))
    assert corpus.catalog.date_range("nonexistent") is None


def test_catalog_summary_is_json_and_has_no_text(corpus):
    summary = corpus.catalog.summary()

    encoded = json.dumps(summary)
    assert summary["documents"] == corpus.catalog.document_count
    assert set(summary["date_ranges_by_type"]) == set(summary["document_types"])
    assert "annual leave" not in encoded.lower()


def test_catalog_for_namespaces_hides_other_levels(corpus):
    viewer = corpus.catalog.for_namespaces(("public", "internal"))

    assert set(viewer.access_levels()) == {"public", "internal"}
    assert all(doc.access_level in ("public", "internal") for doc in viewer.documents)
    assert set(viewer.chunk_counts) == {doc.doc_id for doc in viewer.documents}
    assert viewer.document_count < corpus.catalog.document_count


# --- invalid documents are reported


@pytest.mark.parametrize(
    ("meta", "reason"),
    [
        ({"access_level": "secret"}, "access_level"),
        ({"document_type": "memo"}, "document_type"),
        ({"created_date": "someday"}, "created_date"),
        ({"doc_id": "''"}, "doc_id"),
    ],
)
def test_invalid_front_matter_is_reported_with_the_field(tmp_path, meta, reason):
    write_doc(tmp_path, "good.md", doc_id="POL-1")
    write_doc(tmp_path, "bad.md", **meta)

    result = ingest(tmp_path)

    assert [e.source_path for e in result.errors] == ["bad.md"]
    assert reason in result.errors[0].reason
    assert {c.doc_id for c in result.chunks} == {"POL-1"}


def test_missing_field_is_reported(tmp_path):
    path = tmp_path / "no-title.md"
    path.write_text("---\ndoc_id: X-1\n---\n\nBody.\n")

    (error,) = ingest(tmp_path).errors

    assert "title" in error.reason


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("No front-matter at all.\n", "no front-matter"),
        ("---\ndoc_id: [unclosed\n---\n\nBody\n", "unreadable front-matter"),
    ],
)
def test_unparseable_documents_are_reported(tmp_path, text, reason):
    (tmp_path / "broken.md").write_text(text)

    with pytest.raises(InvalidDocumentError) as raised:
        load_document(tmp_path / "broken.md", tmp_path)

    assert reason in str(raised.value)
    assert [e.source_path for e in ingest(tmp_path).errors] == ["broken.md"]


def test_empty_body_is_reported(tmp_path):
    write_doc(tmp_path, "empty.md", body="")

    assert ingest(tmp_path).errors[0].reason == "empty body"


def test_duplicate_doc_id_is_reported_once(tmp_path):
    write_doc(tmp_path, "a.md")
    write_doc(tmp_path, "b.md")

    result = ingest(tmp_path)

    assert [e.source_path for e in result.errors] == ["b.md"]
    assert "duplicate doc_id 'POL-900'" in result.errors[0].reason
    assert {c.source_path for c in result.chunks} == {"a.md"}


# --- scripts/ingest.py


def test_script_writes_chunks_and_catalog(tmp_path, capsys):
    out = tmp_path / "index"

    assert ingest_script.main(["--docs", str(DOCS), "--out", str(out)]) == 0

    lines = (out / "chunks.jsonl").read_text().splitlines()
    chunks = [Chunk.model_validate_json(line) for line in lines]
    catalog = json.loads((out / "catalog.json").read_text())
    assert len(chunks) == catalog["summary"]["chunks"] > 0
    assert catalog["summary"]["documents"] == len(catalog["documents"])
    assert "documents" in capsys.readouterr().out


def test_script_refuses_to_write_when_a_document_is_invalid(tmp_path, capsys):
    docs = tmp_path / "docs"
    write_doc(docs, "good.md", doc_id="POL-1")
    write_doc(docs, "bad.md", access_level="secret")
    out = tmp_path / "index"

    assert ingest_script.main(["--docs", str(docs), "--out", str(out)]) == 1

    assert not out.exists()
    assert "bad.md" in capsys.readouterr().err


def test_script_with_no_documents_fails(tmp_path):
    assert ingest_script.main(["--docs", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
