"""Parse the corpus into chunks with metadata, and build the catalog (spec §7).

`ingest(docs_dir)` never stops at a bad document: each one that can't be parsed
is reported in `IngestResult.errors`, and the caller decides what to do.
"""

from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Literal

import frontmatter
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from assistant.retrieval.chunking import MAX_TOKENS, OVERLAP_TOKENS, chunk_markdown
from assistant.security.rbac import Namespace

DocumentType = Literal[
    "policy", "architecture", "runbook", "incident_report", "product_spec", "meeting_notes"
]


class DocumentMetadata(BaseModel):
    """The front-matter every document must have."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    department: str = Field(min_length=1)
    document_type: DocumentType
    access_level: Namespace
    created_date: date


class Document(BaseModel):
    metadata: DocumentMetadata
    source_path: str  # relative to the docs folder, with forward slashes
    body: str


class Chunk(BaseModel):
    """One retrievable piece of a document, with the metadata from spec §7."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    chunk_index: int
    title: str
    department: str
    document_type: DocumentType
    access_level: Namespace
    created_date: date
    source_path: str
    text: str

    @property
    def id(self) -> str:
        """Matches the `[doc_id#chunk]` citations in answers."""
        return f"{self.doc_id}#{self.chunk_index}"

    @property
    def namespace(self) -> Namespace:
        return self.access_level

    def vector_metadata(self) -> dict[str, Any]:
        """Flat, JSON-friendly metadata for a vector store."""
        return self.model_dump(mode="json")


class DocumentError(BaseModel):
    source_path: str
    reason: str


class DateRange(BaseModel):
    earliest: date
    latest: date


class Catalog(BaseModel):
    """What the corpus holds, without any document text (read by the RLM's explore step)."""

    documents: list[DocumentMetadata]
    chunk_counts: dict[str, int]  # doc_id -> number of chunks

    @property
    def document_count(self) -> int:
        return len(self.documents)

    @property
    def chunk_count(self) -> int:
        return sum(self.chunk_counts.get(doc.doc_id, 0) for doc in self.documents)

    def document_types(self) -> dict[str, int]:
        return dict(Counter(doc.document_type for doc in self.documents))

    def departments(self) -> dict[str, int]:
        return dict(Counter(doc.department for doc in self.documents))

    def access_levels(self) -> dict[str, int]:
        return dict(Counter(doc.access_level for doc in self.documents))

    def date_range(self, document_type: str | None = None) -> DateRange | None:
        dates = [
            doc.created_date
            for doc in self.documents
            if document_type is None or doc.document_type == document_type
        ]
        return DateRange(earliest=min(dates), latest=max(dates)) if dates else None

    def for_namespaces(self, namespaces: tuple[str, ...] | list[str]) -> "Catalog":
        """Only the documents a role may search, so the catalog never leaks the rest."""
        allowed = [doc for doc in self.documents if doc.access_level in namespaces]
        return Catalog(
            documents=allowed,
            chunk_counts={doc.doc_id: self.chunk_counts.get(doc.doc_id, 0) for doc in allowed},
        )

    def summary(self) -> dict[str, Any]:
        """Counts and date ranges, small enough to put in a prompt."""
        overall = self.date_range()
        return {
            "documents": self.document_count,
            "chunks": self.chunk_count,
            "document_types": self.document_types(),
            "departments": self.departments(),
            "access_levels": self.access_levels(),
            "date_range": overall.model_dump(mode="json") if overall else None,
            "date_ranges_by_type": {
                kind: self.date_range(kind).model_dump(mode="json")  # type: ignore[union-attr]
                for kind in sorted(self.document_types())
            },
        }


class IngestResult(BaseModel):
    chunks: list[Chunk]
    catalog: Catalog
    errors: list[DocumentError]


class InvalidDocumentError(ValueError):
    def __init__(self, source_path: str, reason: str) -> None:
        super().__init__(f"{source_path}: {reason}")
        self.source_path = source_path
        self.reason = reason


def _describe(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'front-matter'}: {error['msg']}"
        for error in exc.errors()
    )


def load_document(path: Path, docs_dir: Path) -> Document:
    """Parse one markdown file; raise `InvalidDocumentError` with the reason if it's not valid."""
    source_path = path.relative_to(docs_dir).as_posix()
    try:
        post = frontmatter.load(path)
    except (yaml.YAMLError, UnicodeDecodeError, ValueError) as exc:
        raise InvalidDocumentError(source_path, f"unreadable front-matter: {exc}") from exc
    if not post.metadata:
        raise InvalidDocumentError(source_path, "no front-matter")
    try:
        metadata = DocumentMetadata.model_validate(post.metadata)
    except ValidationError as exc:
        raise InvalidDocumentError(source_path, _describe(exc)) from exc
    if not post.content.strip():
        raise InvalidDocumentError(source_path, "empty body")
    return Document(metadata=metadata, source_path=source_path, body=post.content)


def chunk_document(
    document: Document, max_tokens: int = MAX_TOKENS, overlap_tokens: int = OVERLAP_TOKENS
) -> list[Chunk]:
    meta = document.metadata.model_dump()
    return [
        Chunk(**meta, chunk_index=index, source_path=document.source_path, text=text)
        for index, text in enumerate(chunk_markdown(document.body, max_tokens, overlap_tokens))
    ]


def ingest(
    docs_dir: Path, max_tokens: int = MAX_TOKENS, overlap_tokens: int = OVERLAP_TOKENS
) -> IngestResult:
    """Load and chunk every `*.md` under `docs_dir`, in path order."""
    documents: list[Document] = []
    errors: list[DocumentError] = []
    for path in sorted(docs_dir.rglob("*.md")):
        try:
            documents.append(load_document(path, docs_dir))
        except InvalidDocumentError as exc:
            errors.append(DocumentError(source_path=exc.source_path, reason=exc.reason))

    seen: dict[str, str] = {}
    unique: list[Document] = []
    for document in documents:
        doc_id = document.metadata.doc_id
        if doc_id in seen:
            errors.append(
                DocumentError(
                    source_path=document.source_path,
                    reason=f"duplicate doc_id {doc_id!r}, already used by {seen[doc_id]}",
                )
            )
            continue
        seen[doc_id] = document.source_path
        unique.append(document)

    chunks = [chunk for doc in unique for chunk in chunk_document(doc, max_tokens, overlap_tokens)]
    counts = Counter(chunk.doc_id for chunk in chunks)
    catalog = Catalog(
        documents=[doc.metadata for doc in unique],
        chunk_counts={doc.metadata.doc_id: counts[doc.metadata.doc_id] for doc in unique},
    )
    return IngestResult(chunks=chunks, catalog=catalog, errors=errors)
