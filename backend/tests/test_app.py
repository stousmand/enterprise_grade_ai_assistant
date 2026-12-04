import logging
import uuid

import structlog
from fastapi.testclient import TestClient

from assistant.api.middleware import REQUEST_ID_HEADER


def test_health_is_up_and_reports_each_dependency(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert set(body["dependencies"]) == {"llm", "pinecone", "mcp"}
    # The test settings have no API keys, so the app runs degraded.
    assert body["status"] == "degraded"
    assert body["dependencies"]["pinecone"]["status"] == "not_configured"


def test_incoming_request_id_is_echoed(client):
    response = client.get("/health", headers={REQUEST_ID_HEADER: "abc-123"})

    assert response.headers[REQUEST_ID_HEADER] == "abc-123"


def test_missing_request_id_gets_a_new_uuid(client):
    first = client.get("/health").headers[REQUEST_ID_HEADER]
    second = client.get("/health").headers[REQUEST_ID_HEADER]

    assert uuid.UUID(first) and uuid.UUID(second)
    assert first != second


def test_unsafe_request_id_is_replaced(client):
    for bad in ("has spaces", "x" * 129, "semi;colon", ""):
        echoed = client.get("/health", headers={REQUEST_ID_HEADER: bad}).headers[
            REQUEST_ID_HEADER
        ]
        assert echoed != bad
        assert uuid.UUID(echoed)


def test_request_id_is_on_error_responses(app):
    @app.get("/boom")
    def boom():
        raise RuntimeError("kaboom")

    client = TestClient(app)

    for path, status in (("/boom", 500), ("/missing", 404)):
        response = client.get(path, headers={REQUEST_ID_HEADER: "err-1"})
        assert response.status_code == status
        assert response.headers[REQUEST_ID_HEADER] == "err-1"


def test_request_id_is_on_state_for_endpoints(app):
    from fastapi import Request

    @app.get("/whoami")
    def whoami(request: Request):
        return {"request_id": request.state.request_id}

    response = TestClient(app).get("/whoami", headers={REQUEST_ID_HEADER: "state-1"})

    assert response.json() == {"request_id": "state-1"}


def test_log_lines_during_a_request_carry_its_request_id(app, logs):
    @app.get("/work")
    def work():
        structlog.get_logger("test").info("doing_work")
        logging.getLogger("some.library").warning("stdlib message")
        return {}

    TestClient(app).get("/work", headers={REQUEST_ID_HEADER: "log-42"})

    assert logs.events("doing_work")[0]["request_id"] == "log-42"
    assert logs.events("stdlib message")[0]["request_id"] == "log-42"


def test_each_request_writes_one_json_access_line(client, logs):
    client.get("/health", headers={REQUEST_ID_HEADER: "access-1"})

    (line,) = logs.events("request")
    assert line["request_id"] == "access-1"
    assert line["method"] == "GET"
    assert line["path"] == "/health"
    assert line["status"] == 200
    assert line["level"] == "info"
    assert "timestamp" in line and "duration_ms" in line


def test_every_log_line_is_json(app, logs):
    @app.get("/boom")
    def boom():
        raise RuntimeError("kaboom")

    client = TestClient(app)
    client.get("/health")
    client.get("/boom")

    assert logs.raw_lines
    assert len(logs.lines) == len(logs.raw_lines)


def test_request_context_does_not_leak_between_requests(client, logs):
    client.get("/health", headers={REQUEST_ID_HEADER: "first"})
    structlog.get_logger("test").info("after_request")

    assert "request_id" not in logs.events("after_request")[0]
