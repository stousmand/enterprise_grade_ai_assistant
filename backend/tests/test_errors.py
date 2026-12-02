import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

from assistant.errors import (
    AssistantError,
    ForbiddenError,
    LLMError,
    MCPError,
    ToolTimeout,
    ValidationError,
    VectorStoreError,
)

CASES = [
    (LLMError, 503, "llm_unavailable"),
    (VectorStoreError, 503, "vector_store_unavailable"),
    (MCPError, 502, "mcp_error"),
    (ToolTimeout, 504, "tool_timeout"),
    (ValidationError, 422, "invalid_request"),
    (ForbiddenError, 403, "forbidden"),
]


def raising(app, exc: Exception) -> TestClient:
    @app.get("/raise")
    def endpoint():
        raise exc

    return TestClient(app)


@pytest.mark.parametrize(("error", "status", "code"), CASES)
def test_custom_error_maps_to_status_and_body(app, error, status, code):
    response = raising(app, error("details for the user")).get("/raise")

    assert response.status_code == status
    assert response.json() == {"code": code, "message": "details for the user"}


@pytest.mark.parametrize(("error", "status", "code"), CASES)
def test_custom_error_has_a_default_message(app, error, status, code):
    body = raising(app, error()).get("/raise").json()

    assert body["code"] == code
    assert body["message"] == error.default_message


@pytest.mark.parametrize(("error", "status", "code"), CASES)
def test_custom_errors_share_a_base(error, status, code):
    assert issubclass(error, AssistantError)


def test_unexpected_error_is_500_without_traceback(app, logs):
    response = raising(app, RuntimeError("secret internals")).get("/raise")

    assert response.status_code == 500
    assert response.json() == {"code": "internal_error", "message": "Internal server error."}
    assert "Traceback" not in response.text
    assert "secret internals" not in response.text
    # The traceback goes to the log instead.
    (line,) = logs.events("unhandled_error")
    assert "secret internals" in line["exception"]


def test_unknown_route_is_not_found(client):
    response = client.get("/no-such-route")

    assert response.status_code == 404
    assert response.json() == {"code": "not_found", "message": "Not Found"}


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "unauthorized"), (403, "forbidden"), (429, "rate_limited"), (418, "http_error")],
)
def test_http_exception_keeps_status_detail_and_headers(app, status, code):
    response = raising(
        app, HTTPException(status, detail="nope", headers={"Retry-After": "7"})
    ).get("/raise")

    assert response.status_code == status
    assert response.json() == {"code": code, "message": "nope"}
    assert response.headers["Retry-After"] == "7"


def test_request_validation_error_names_field_but_not_value(app):
    class Login(BaseModel):
        username: str
        password: str

    @app.post("/login")
    def login(body: Login):
        return {}

    response = TestClient(app).post("/login", json={"password": "hunter2-secret"})

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "invalid_request"
    assert "username" in body["message"]
    assert "hunter2-secret" not in response.text
