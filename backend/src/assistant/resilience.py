"""Retries, fault injection and dependency health (spec §11, BE-21).

- **Retries:** `retrying()` gives a tenacity loop that retries transient errors
  (timeouts, connection errors, HTTP 408/409/429/5xx, Anthropic overloads) with
  exponential backoff. The LLM, Pinecone and MCP calls use it.
- **Fault injection:** `FAULT_LLM`, `FAULT_PINECONE` and `FAULT_MCP` make that
  dependency raise `InjectedFault` on every call, so each fallback path can be
  shown on demand: Sonnet → Haiku → canned reply, Pinecone → local BM25, and an
  MCP error result the tool agent carries on from.
- **Health:** each dependency reports what happened on its last call to a
  `Health` tracker, which `GET /health` returns. It never makes a call itself,
  so it costs nothing and can't hang.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

import structlog
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

from assistant.config import Settings

log = structlog.get_logger(__name__)

ATTEMPTS = 3
TRANSIENT_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
TRANSIENT_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "OverloadedError",
        "ServiceUnavailableError",
        "ServiceException",
    }
)


BACKOFF_SECONDS = 0.25  # first wait; doubles each attempt (tests set it to 0)
MAX_BACKOFF_SECONDS = 2.0


def backoff(attempt: int) -> float:
    """Seconds to wait after failed attempt number `attempt` (1-based)."""
    return min(BACKOFF_SECONDS * 2 ** (attempt - 1), MAX_BACKOFF_SECONDS)


def retry_wait() -> wait_base:
    return wait_exponential(multiplier=BACKOFF_SECONDS, max=MAX_BACKOFF_SECONDS)


class InjectedFault(ConnectionError):
    """A failure forced by a `FAULT_*` flag. Transient, so it's retried like a real one."""

    def __init__(self, flag: str) -> None:
        super().__init__(f"{flag} is set")
        self.flag = flag


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if isinstance(status, int) and status in TRANSIENT_STATUS:
        return True
    return type(exc).__name__ in TRANSIENT_NAMES


def retrying(
    what: str,
    attempts: int = ATTEMPTS,
    retry_on: Callable[[BaseException], bool] = is_transient,
) -> AsyncRetrying:
    """`async for attempt in retrying("pinecone"): with attempt: ...`"""

    def before_sleep(state: RetryCallState) -> None:
        error = state.outcome.exception() if state.outcome else None
        log.warning(
            "retrying", what=what, attempt=state.attempt_number, error=type(error).__name__
        )

    return AsyncRetrying(
        retry=retry_if_exception(retry_on),
        stop=stop_after_attempt(attempts),
        wait=retry_wait(),
        before_sleep=before_sleep,
        reraise=True,
    )


async def call_with_retries(what: str, fn: Callable[[], Any], attempts: int = ATTEMPTS) -> Any:
    async for attempt in retrying(what, attempts):
        with attempt:
            return await fn()
    raise AssertionError("unreachable")  # pragma: no cover


# --- health

Status = Literal[
    "ok", "unknown", "down", "degraded", "not_configured", "disabled", "fault_injected"
]
HEALTHY: frozenset[str] = frozenset({"ok", "unknown"})
_PINNED: frozenset[str] = frozenset({"not_configured", "disabled", "fault_injected"})


class Health:
    """The last known status of each dependency: `llm` (per model), `pinecone`, `mcp`."""

    def __init__(self) -> None:
        self._status: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_settings(cls, settings: Settings) -> "Health":
        """What config alone says, before any call has been made."""
        health = cls()
        llm: Status = "not_configured" if settings.anthropic_api_key is None else "unknown"
        if settings.fault_llm:
            llm = "fault_injected"
        health.set("llm:smart", llm)
        health.set("llm:fast", llm)
        pinecone: Status = "not_configured" if settings.pinecone_api_key is None else "unknown"
        health.set("pinecone", "fault_injected" if settings.fault_pinecone else pinecone)
        mcp: Status = "unknown" if settings.mcp_enabled else "disabled"
        health.set("mcp", "fault_injected" if settings.fault_mcp and settings.mcp_enabled else mcp)
        return health

    def set(self, name: str, status: Status, error: str | None = None) -> None:
        entry: dict[str, Any] = {"status": status, "checked": _now()}
        if error:
            entry["error"] = error[:200]
        self._status[name] = entry

    def ok(self, name: str) -> None:
        if self.status(name) not in _PINNED:
            self.set(name, "ok")

    def failed(self, name: str, exc: BaseException, status: Status = "down") -> None:
        if self.status(name) not in _PINNED:
            self.set(name, status, f"{type(exc).__name__}: {exc}")

    def status(self, name: str) -> str | None:
        entry = self._status.get(name)
        return entry["status"] if entry else None

    def report(self) -> dict[str, Any]:
        """`{status: ok|degraded, dependencies: {llm, pinecone, mcp}}`."""
        dependencies: dict[str, Any] = {}
        models = {k.split(":", 1)[1]: v for k, v in self._status.items() if k.startswith("llm:")}
        if models:
            worst = next(
                (m["status"] for m in models.values() if m["status"] not in HEALTHY),
                "ok" if all(m["status"] == "ok" for m in models.values()) else "unknown",
            )
            dependencies["llm"] = {"status": worst, "models": models}
        for name, entry in self._status.items():
            if not name.startswith("llm:"):
                dependencies[name] = entry
        healthy = all(d["status"] in HEALTHY for d in dependencies.values())
        return {"status": "ok" if healthy else "degraded", "dependencies": dependencies}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
