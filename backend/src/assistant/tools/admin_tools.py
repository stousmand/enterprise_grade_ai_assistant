"""Admin tools: `reindex_documents` and `view_audit_log` (spec §8).

RBAC gives them to admins only, and both need approval: the tool agent hands
the call to the `hitl` node, which pauses the graph with `interrupt()` until the
admin approves or rejects it (`POST /chat/resume`).
"""

import asyncio
import re
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from assistant.retrieval.ingest import ingest
from assistant.security.rbac import NAMESPACES, Namespace
from assistant.tools.base import ToolContext, ToolOutput, ToolSpec

_RELATIVE = re.compile(r"^last (\d{1,3}) (hour|day|week)s?$")


class ReindexArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    namespaces: list[Namespace] = Field(
        default_factory=lambda: list(NAMESPACES), min_length=1, max_length=len(NAMESPACES)
    )
    reason: str = Field(default="requested in chat", min_length=1, max_length=200)


async def reindex_documents(context: ToolContext, args: ReindexArgs) -> ToolOutput:
    """Re-read the corpus and rebuild the local index for the namespaces.

    Pinecone isn't touched: its vectors are rebuilt by `scripts/ingest.py`.
    """
    store = context.store
    if context.settings is None or not hasattr(store, "rebuild_local"):
        raise RuntimeError("the document store can't be reindexed from here")
    corpus = await asyncio.to_thread(ingest, context.settings.docs_dir)
    namespaces = sorted(set(args.namespaces))
    rebuilt = store.rebuild_local(corpus.chunks, namespaces)
    counts = Counter(chunk.access_level for chunk in rebuilt)
    total = sum(counts[namespace] for namespace in namespaces)
    noun = "namespace" if len(namespaces) == 1 else "namespaces"
    return ToolOutput(
        summary=(
            f"Reindexing finished: {total:,} chunks across {len(namespaces)} {noun} "
            "were rebuilt in the local index."
        ),
        data={"namespaces": {n: counts[n] for n in namespaces}, "reason": args.reason},
    )


def parse_since(value: str, now: datetime | None = None) -> datetime:
    """`last N hours|days|weeks`, or an ISO date, as a UTC datetime."""
    now = now or datetime.now(UTC)
    text = " ".join(value.lower().split())
    match = _RELATIVE.match(text)
    if match:
        amount, unit = int(match.group(1)), match.group(2)
        return now - timedelta(**{f"{unit}s": amount})
    day = date.fromisoformat(text)
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


class AuditLogArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    since: Annotated[
        str, Field(description="'last 7 days', 'last 24 hours' or a date (YYYY-MM-DD)")
    ] = "last 7 days"
    limit: int = Field(default=50, ge=1, le=200)

    @field_validator("since")
    @classmethod
    def _since(cls, value: str) -> str:
        try:
            parse_since(value)
        except ValueError:
            raise ValueError("use 'last N days', 'last N hours' or YYYY-MM-DD") from None
        return value


async def view_audit_log(context: ToolContext, args: AuditLogArgs) -> ToolOutput:
    if context.audit is None:
        raise RuntimeError("no audit log is configured")
    entries = context.audit.entries(parse_since(args.since), args.limit)
    noun = "event" if len(entries) == 1 else "events"
    return ToolOutput(summary=f"{len(entries)} {noun} since {args.since}", data=entries)


REINDEX = ToolSpec(
    name="reindex_documents",
    description=(
        "Rebuild the search index for the given document namespaces. Needs the admin's "
        "approval before it runs."
    ),
    args=ReindexArgs,
    run=reindex_documents,
    needs_approval=True,
)

AUDIT_LOG = ToolSpec(
    name="view_audit_log",
    description=(
        "Read the audit log of tool calls and approvals. Needs the admin's approval "
        "before it runs."
    ),
    args=AuditLogArgs,
    run=view_audit_log,
    needs_approval=True,
)
