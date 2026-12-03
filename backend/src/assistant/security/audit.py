"""An in-memory audit log of tool calls and approvals (spec §8, admin tools).

The tool agent records every tool call and refusal, and the HITL node every
approval decision. `view_audit_log` reads it. It keeps the newest
`MAX_ENTRIES` events and is lost on restart; the structured logs are the
durable record.
"""

from collections import deque
from datetime import UTC, datetime
from typing import Any

import structlog

from assistant.security.auth import User

MAX_ENTRIES = 1_000

log = structlog.get_logger(__name__)


class AuditLog:
    def __init__(self, max_entries: int = MAX_ENTRIES) -> None:
        self._entries: deque[dict[str, Any]] = deque(maxlen=max_entries)

    def record(self, event: str, user: User, **detail: Any) -> None:
        entry = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "event": event,
            "user": user.username,
            "role": user.role,
            **detail,
        }
        self._entries.append(entry)
        log.info("audit", entry=entry)

    def entries(self, since: datetime, limit: int) -> list[dict[str, Any]]:
        """Events at or after `since`, newest first."""
        found = [e for e in reversed(self._entries) if datetime.fromisoformat(e["time"]) >= since]
        return found[:limit]
