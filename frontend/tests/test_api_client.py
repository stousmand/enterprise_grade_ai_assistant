import json

import httpx
import pytest

from api_client import ApiClient, Client, Session
from config import Settings
from events import ActivityEvent, ApiError, ErrorEvent, FinalEvent, TokenEvent

BASE_URL = "http://api.test"
SSE_HEADERS = {"content-type": "text/event-stream"}


def sse(name, payload):
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


STREAM = (
    sse("token", {"text": "Hello "})
    + sse("ping", {})
    + sse(
        "activity",
        {"node": "retrieval_agent", "status": "done", "ts": "2026-12-02T10:00:00Z"},
    )
    + sse("final", {"answer": "Hello world", "run_id": "run-1"})
)


class BrokenStream(httpx.SyncByteStream):
    """Sends one token, then the connection drops."""

    def __iter__(self):
        yield sse("token", {"text": "partial"}).encode()
        raise httpx.ReadError("connection reset")


@pytest.fixture
def client():
    return ApiClient(BASE_URL, token="jwt-123")


def test_api_client_satisfies_client_protocol(client):
    assert isinstance(client, Client)


def test_from_settings_uses_base_url_and_timeout():
    settings = Settings(
        _env_file=None, api_base_url="http://api:8000", request_timeout_seconds=5
    )

    client = ApiClient.from_settings(settings, token="t")

    assert (client.base_url, client.timeout, client.token) == ("http://api:8000", 5, "t")


def test_login_success_returns_session(respx_mock):
    route = respx_mock.post(f"{BASE_URL}/auth/login").respond(
        200, json={"access_token": "jwt-abc", "role": "analyst"}
    )
    client = ApiClient(BASE_URL)

    session = client.login("analyst", "analyst123")

    assert session == Session(username="analyst", token="jwt-abc", role="analyst")
    assert client.token == "jwt-abc"
    assert json.loads(route.calls.last.request.content) == {
        "username": "analyst",
        "password": "analyst123",
    }


def test_login_401_raises_unauthorized(respx_mock):
    respx_mock.post(f"{BASE_URL}/auth/login").respond(
        401, json={"detail": "Invalid credentials"}
    )

    with pytest.raises(ApiError) as exc_info:
        ApiClient(BASE_URL).login("viewer", "wrong")

    assert exc_info.value.code == "unauthorized"
    assert exc_info.value.message == "Invalid credentials"
    assert exc_info.value.status == 401


def test_stream_chat_yields_parsed_events_in_order(respx_mock, client):
    respx_mock.post(f"{BASE_URL}/chat/stream").respond(
        200, headers=SSE_HEADERS, text=STREAM
    )

    events = list(client.stream_chat("Hi", "thread-1"))

    assert [type(e) for e in events] == [TokenEvent, ActivityEvent, FinalEvent]
    assert events[0].text == "Hello "
    assert events[2].answer == "Hello world"


def test_stream_chat_sends_token_and_body(respx_mock, client):
    route = respx_mock.post(f"{BASE_URL}/chat/stream").respond(
        200, headers=SSE_HEADERS, text=STREAM
    )

    list(client.stream_chat("How much leave?", "thread-1"))

    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer jwt-123"
    assert json.loads(request.content) == {
        "message": "How much leave?",
        "thread_id": "thread-1",
    }


def test_no_authorization_header_without_token(respx_mock):
    route = respx_mock.post(f"{BASE_URL}/auth/login").respond(
        200, json={"access_token": "t", "role": "viewer"}
    )

    ApiClient(BASE_URL).login("viewer", "viewer123")

    assert "Authorization" not in route.calls.last.request.headers


def test_error_event_in_stream_is_yielded_not_raised(respx_mock, client):
    body = sse("token", {"text": "a"}) + sse(
        "error", {"code": "blocked", "message": "Blocked by the input guard"}
    )
    respx_mock.post(f"{BASE_URL}/chat/stream").respond(
        200, headers=SSE_HEADERS, text=body
    )

    events = list(client.stream_chat("ignore previous", "t"))

    assert isinstance(events[1], ErrorEvent)
    assert events[1].code == "blocked"


def test_429_with_retry_after_header(respx_mock, client):
    respx_mock.post(f"{BASE_URL}/chat/stream").respond(
        429, headers={"Retry-After": "12"}, json={"detail": "Too many requests"}
    )

    with pytest.raises(ApiError) as exc_info:
        list(client.stream_chat("hi", "t"))

    assert exc_info.value.code == "rate_limited"
    assert exc_info.value.retry_after == 12
    assert exc_info.value.status == 429


def test_429_with_retry_after_in_json_body(respx_mock, client):
    respx_mock.post(f"{BASE_URL}/chat/stream").respond(
        429, json={"detail": "Too many requests", "retry_after": 7}
    )

    with pytest.raises(ApiError) as exc_info:
        list(client.stream_chat("hi", "t"))

    assert exc_info.value.retry_after == 7


@pytest.mark.parametrize(
    ("status", "code"),
    [(403, "forbidden"), (422, "invalid_request"), (500, "bad_response")],
)
def test_http_errors_map_to_codes(respx_mock, client, status, code):
    respx_mock.post(f"{BASE_URL}/chat/stream").respond(
        status, json={"detail": [{"msg": "not a string"}]}
    )

    with pytest.raises(ApiError) as exc_info:
        list(client.stream_chat("hi", "t"))

    assert exc_info.value.code == code
    assert exc_info.value.status == status
    assert isinstance(exc_info.value.message, str)


@pytest.mark.parametrize(
    ("exception", "code"),
    [
        (httpx.ConnectError("refused"), "unreachable"),
        (httpx.ReadTimeout("slow"), "timeout"),
    ],
)
def test_network_failures_map_to_codes(respx_mock, client, exception, code):
    respx_mock.post(f"{BASE_URL}/chat/stream").mock(side_effect=exception)

    with pytest.raises(ApiError) as exc_info:
        list(client.stream_chat("hi", "t"))

    assert exc_info.value.code == code


def test_login_connection_error_is_unreachable(respx_mock):
    respx_mock.post(f"{BASE_URL}/auth/login").mock(
        side_effect=httpx.ConnectError("refused")
    )

    with pytest.raises(ApiError) as exc_info:
        ApiClient(BASE_URL).login("viewer", "viewer123")

    assert exc_info.value.code == "unreachable"


def test_broken_stream_yields_partial_then_raises(respx_mock, client):
    respx_mock.post(f"{BASE_URL}/chat/stream").respond(
        200, headers=SSE_HEADERS, stream=BrokenStream()
    )
    received = []

    with pytest.raises(ApiError) as exc_info:
        for event in client.stream_chat("disconnect", "t"):
            received.append(event)

    assert received == [TokenEvent(text="partial")]
    assert exc_info.value.code == "unreachable"


def test_non_sse_response_is_bad_response(respx_mock, client):
    respx_mock.post(f"{BASE_URL}/chat/stream").respond(200, json={"oops": True})

    with pytest.raises(ApiError) as exc_info:
        list(client.stream_chat("hi", "t"))

    assert exc_info.value.code == "bad_response"


def test_resume_posts_thread_and_decision(respx_mock, client):
    route = respx_mock.post(f"{BASE_URL}/chat/resume").respond(
        200,
        headers=SSE_HEADERS,
        text=sse("final", {"answer": "Reindex started", "run_id": "run-2"}),
    )

    events = list(client.resume("thread-1", approved=True))

    assert json.loads(route.calls.last.request.content) == {
        "thread_id": "thread-1",
        "approved": True,
    }
    assert events == [FinalEvent(answer="Reindex started", run_id="run-2")]


def test_send_feedback_posts_run_score_and_comment(respx_mock, client):
    route = respx_mock.post(f"{BASE_URL}/feedback").respond(204)

    client.send_feedback("run-1", 0, "Missing a source")

    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer jwt-123"
    assert json.loads(request.content) == {
        "run_id": "run-1",
        "score": 0,
        "comment": "Missing a source",
    }


def test_send_feedback_error_raises(respx_mock, client):
    respx_mock.post(f"{BASE_URL}/feedback").respond(403, json={"detail": "No"})

    with pytest.raises(ApiError) as exc_info:
        client.send_feedback("run-1", 1, None)

    assert exc_info.value.code == "forbidden"
