"""HTTP client for the backend API; every failure surfaces as ApiError."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol, runtime_checkable

import httpx
from httpx_sse import SSEError, connect_sse
from pydantic import BaseModel

from config import Settings
from events import ApiError, Event, parse_event

STATUS_CODES = {
    401: "unauthorized",
    403: "forbidden",
    422: "invalid_request",
    429: "rate_limited",
}


class Session(BaseModel):
    """What a successful login returns."""

    username: str
    token: str
    role: str


@runtime_checkable
class Client(Protocol):
    """Shared by ApiClient and the mock client, so the UI works with either."""

    def login(self, username: str, password: str) -> Session: ...

    def stream_chat(self, message: str, thread_id: str) -> Iterator[Event]: ...

    def resume(self, thread_id: str, approved: bool) -> Iterator[Event]: ...

    def send_feedback(self, run_id: str, score: int, comment: str | None) -> None: ...


class ApiClient:
    """Talks to the FastAPI backend.

    Each call opens and closes its own httpx client, so nothing leaks across
    Streamlit reruns. Error events inside a stream are yielded like any other
    event; HTTP errors and network failures raise ApiError, even mid-stream,
    so the caller keeps whatever it has already received.
    """

    def __init__(
        self, base_url: str, token: str | None = None, timeout: float = 30.0
    ) -> None:
        self.base_url = base_url
        self.token = token
        self.timeout = timeout

    @classmethod
    def from_settings(cls, settings: Settings, token: str | None = None) -> "ApiClient":
        return cls(settings.api_base_url, token, settings.request_timeout_seconds)

    def login(self, username: str, password: str) -> Session:
        with _translate_errors(), self._http() as http:
            response = http.post(
                "/auth/login", json={"username": username, "password": password}
            )
            _raise_for_status(response)
            body = response.json()
        session = Session(
            username=username, token=body["access_token"], role=body["role"]
        )
        self.token = session.token
        return session

    def stream_chat(self, message: str, thread_id: str) -> Iterator[Event]:
        yield from self._stream(
            "/chat/stream", {"message": message, "thread_id": thread_id}
        )

    def resume(self, thread_id: str, approved: bool) -> Iterator[Event]:
        yield from self._stream(
            "/chat/resume", {"thread_id": thread_id, "approved": approved}
        )

    def send_feedback(self, run_id: str, score: int, comment: str | None) -> None:
        with _translate_errors(), self._http() as http:
            response = http.post(
                "/feedback",
                json={"run_id": run_id, "score": score, "comment": comment},
            )
            _raise_for_status(response)

    def _http(self) -> httpx.Client:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        return httpx.Client(
            base_url=self.base_url, headers=headers, timeout=self.timeout
        )

    def _stream(self, path: str, payload: dict[str, Any]) -> Iterator[Event]:
        with _translate_errors(), self._http() as http:
            with connect_sse(http, "POST", path, json=payload) as source:
                if not source.response.is_success:
                    source.response.read()
                    _raise_for_status(source.response)
                for sse in source.iter_sse():
                    event = parse_event(sse.event, sse.data)
                    if event is not None:
                        yield event


@contextmanager
def _translate_errors() -> Iterator[None]:
    try:
        yield
    except SSEError as exc:
        raise ApiError("bad_response", f"Unexpected stream response: {exc}") from exc
    except httpx.TimeoutException as exc:
        raise ApiError("timeout", "The server took too long to respond.") from exc
    except httpx.TransportError as exc:
        raise ApiError("unreachable", "Could not reach the server.") from exc


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        body = response.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    detail = body.get("detail") or body.get("message")
    message = detail if isinstance(detail, str) else response.reason_phrase
    retry_after = _retry_after(response, body) if response.status_code == 429 else None
    raise ApiError(
        STATUS_CODES.get(response.status_code, "bad_response"),
        message,
        retry_after=retry_after,
        status=response.status_code,
    )


def _retry_after(response: httpx.Response, body: dict[str, Any]) -> int | None:
    for value in (response.headers.get("Retry-After"), body.get("retry_after")):
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None
