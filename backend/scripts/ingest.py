"""Chunk the corpus and write the chunks and catalog locally (spec §7).

Usage: uv run python scripts/ingest.py [--docs DIR] [--out DIR] [--upload]

Writes `chunks.jsonl` (one chunk per line) and `catalog.json` to --out. If any
document is invalid it lists them and exits with status 1, writing nothing.

--upload also embeds the chunks and upserts them to the Pinecone index named by
PINECONE_INDEX (created if missing), one namespace per access level. It needs
PINECONE_API_KEY in the environment or backend/.env.
"""

import argparse
import json
import sys
from pathlib import Path

from assistant.config import get_settings
from assistant.errors import NotConfiguredError
from assistant.retrieval.bm25 import BM25Encoder
from assistant.retrieval.ingest import IngestResult, ingest
from assistant.retrieval.pinecone_store import (
    PineconeEmbedder,
    PineconeIndex,
    ensure_index,
    pinecone_client,
    upload,
)

BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_DOCS = BACKEND / "data" / "docs"
DEFAULT_OUT = BACKEND / "data" / "index"


def write_index(result: IngestResult, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as file:
        for chunk in result.chunks:
            file.write(chunk.model_dump_json() + "\n")
    catalog = {**result.catalog.model_dump(mode="json"), "summary": result.catalog.summary()}
    (out / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--upload", action="store_true", help="also upload to Pinecone")
    args = parser.parse_args(argv)

    result = ingest(args.docs)
    if result.errors:
        print(f"{len(result.errors)} invalid document(s); nothing written:", file=sys.stderr)
        for error in result.errors:
            print(f"  {error.source_path}: {error.reason}", file=sys.stderr)
        return 1
    if not result.chunks:
        print(f"No documents found in {args.docs}; nothing written.", file=sys.stderr)
        return 1

    write_index(result, args.out)
    summary = result.catalog.summary()
    print(f"{summary['documents']} documents, {summary['chunks']} chunks -> {args.out}")
    for level, count in sorted(summary["access_levels"].items()):
        print(f"  {level}: {count} documents")

    if args.upload:
        return upload_chunks(result)
    return 0


def upload_chunks(result: IngestResult) -> int:
    settings = get_settings()
    try:
        client = pinecone_client(settings)
    except NotConfiguredError as exc:
        print(f"Upload failed: {exc.message}", file=sys.stderr)
        return 1
    index = PineconeIndex(ensure_index(client, settings.pinecone_index))
    encoder = BM25Encoder().fit(chunk.text for chunk in result.chunks)
    counts = upload(result.chunks, index, PineconeEmbedder(client), encoder)
    print(f"Uploaded to Pinecone index {settings.pinecone_index!r}:")
    for namespace, count in sorted(counts.items()):
        print(f"  {namespace}: {count} chunks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
