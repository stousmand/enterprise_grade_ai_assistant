"""SSE event models shared by the API client, the mock and the UI (spec §5)."""

import json
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, ValidationError


class Citation(BaseModel):
    """One source chunk backing the answer; field names follow the retrieval metadata."""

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
    status: Literal["running", "done", "failed", "degraded"]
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
    retry_after: int | None = Field(default=None, ge=0)


Event = TokenEvent | ActivityEvent | InterruptEvent | FinalEvent | ErrorEvent

EVENT_MODELS: dict[str, type[Event]] = {
    model.name: model
    for model in (TokenEvent, ActivityEvent, InterruptEvent, FinalEvent, ErrorEvent)
}


def parse_event(name: str, data: str | Mapping[str, Any]) -> Event | None:
    """Turn one SSE message into a model.

    Unknown event names return None so the caller can skip them. Malformed
    payloads return an ErrorEvent with code "malformed_event" and never raise.
    """
    model = EVENT_MODELS.get(name)
    if model is None:
        return None
    try:
        payload = json.loads(data) if isinstance(data, str) else data
        return model.model_validate(payload)
    except (ValueError, ValidationError) as exc:
        return ErrorEvent(
            code="malformed_event",
            message=f"Malformed '{name}' event: {exc.__class__.__name__}",
        )


class ApiError(Exception):
    """A failed call or stream; `code` is what the UI branches on (spec §6)."""

    def __init__(
        self,
        code: str,
        message: str = "",
        retry_after: int | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message or code
        self.retry_after = retry_after
        self.status = status

    @classmethod
    def from_event(cls, event: ErrorEvent) -> "ApiError":
        return cls(event.code, event.message, retry_after=event.retry_after)

    def __repr__(self) -> str:
        return (
            f"ApiError(code={self.code!r}, message={self.message!r}, "
            f"retry_after={self.retry_after!r}, status={self.status!r})"
        )
