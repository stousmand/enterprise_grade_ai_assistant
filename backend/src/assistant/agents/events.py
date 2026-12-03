"""The SSE events sent to the UI (spec §3, frontend.md §5), and how nodes publish them.

Nodes never build SSE frames. They call `activity()` or `token()`, which write to
LangGraph's custom stream; `agents/stream.py` turns that stream into these models.
"""

from datetime import UTC, date, datetime
from typing import Any, ClassVar, Literal

from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field

ActivityStatus = Literal["running", "done", "failed", "degraded"]


class Citation(BaseModel):
    """One source chunk backing the answer, in the frontend's shape."""

    doc_id: str
    chunk_index: int
    title: str
    excerpt: str
    document_type: str | None = None
    access_level: str | None = None
    created_date: date | None = None


class TokenEvent(BaseModel):
    name: ClassVar[str] = "token"

    text: str


class ActivityEvent(BaseModel):
    name: ClassVar[str] = "activity"

    node: str
    status: ActivityStatus
    detail: dict[str, Any] = Field(default_factory=dict)
    ts: datetime


class InterruptEvent(BaseModel):
    name: ClassVar[str] = "interrupt"

    action: str
    args: dict[str, Any] = Field(default_factory=dict)
    thread_id: str


class FinalEvent(BaseModel):
    name: ClassVar[str] = "final"

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    run_id: str
    trace_url: str | None = None
    degraded: bool = False


class ErrorEvent(BaseModel):
    name: ClassVar[str] = "error"

    code: str
    message: str
    retry_after: int | None = None


Event = TokenEvent | ActivityEvent | InterruptEvent | FinalEvent | ErrorEvent

# Keys of the dicts nodes write to the custom stream.
ACTIVITY = "activity"
TOKEN = "token"


def _write(payload: dict[str, Any]) -> None:
    try:
        writer = get_stream_writer()
    except RuntimeError:  # called outside a graph run, e.g. a node unit test
        return
    writer(payload)


def activity(node: str, status: ActivityStatus, **detail: Any) -> None:
    """Publish one activity row, stamped with the current time."""
    event = ActivityEvent(node=node, status=status, detail=detail, ts=datetime.now(UTC))
    _write({ACTIVITY: event.model_dump(mode="json")})


def token(text: str) -> None:
    """Publish answer text that doesn't come from an LLM, such as a canned reply."""
    if text:
        _write({TOKEN: text})
