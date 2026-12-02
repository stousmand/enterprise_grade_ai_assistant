from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient

from assistant.api.main import create_app
from assistant.config import Settings
from assistant.security.auth import CurrentUser, User, create_access_token

DEMO_USERS = [("viewer", "viewer123"), ("analyst", "analyst123"), ("admin", "admin123")]


@pytest.fixture
def protected(app) -> TestClient:
    """The app plus a route that needs a signed-in user."""

    @app.get("/me")
    def me(user: CurrentUser):
        return user.model_dump()

    return TestClient(app)


def login(client: TestClient, username: str, password: str, **extra):
    return client.post("/auth/login", json={"username": username, "password": password, **extra})


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def assert_unauthorized(response, message: str | None = None):
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"
    assert response.headers["WWW-Authenticate"] == "Bearer"
    if message:
        assert message in response.json()["message"]


# --- POST /auth/login


@pytest.mark.parametrize(("username", "password"), DEMO_USERS)
def test_demo_user_logs_in_with_their_role(client, settings, username, password):
    response = login(client, username, password)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"access_token", "role"}
    assert body["role"] == username
    claims = jwt.decode(body["access_token"], settings.jwt_secret.get_secret_value(), ["HS256"])
    assert claims["sub"] == username
    assert claims["role"] == username


def test_token_expires_after_configured_minutes(client, settings):
    token = login(client, "viewer", "viewer123").json()["access_token"]

    claims = jwt.decode(token, settings.jwt_secret.get_secret_value(), ["HS256"])
    assert claims["exp"] - claims["iat"] == settings.jwt_expire_minutes * 60


@pytest.mark.parametrize(
    ("username", "password"),
    [
        ("analyst", "wrong-password"),
        ("analyst", "viewer123"),
        ("nobody", "analyst123"),
        ("Analyst", "analyst123"),
        ("analyst", "analyst123" + "x" * 80),
    ],
)
def test_bad_credentials_are_unauthorized(client, username, password):
    assert_unauthorized(login(client, username, password), "Invalid username or password")


def test_role_in_login_body_is_ignored(client, settings):
    response = login(client, "viewer", "viewer123", role="admin")

    assert response.json()["role"] == "viewer"
    claims = jwt.decode(
        response.json()["access_token"], settings.jwt_secret.get_secret_value(), ["HS256"]
    )
    assert claims["role"] == "viewer"


@pytest.mark.parametrize(
    "body", [{"username": "viewer"}, {"password": "viewer123"}, {"username": "", "password": "x"}]
)
def test_incomplete_login_body_is_invalid_request(client, body):
    response = client.post("/auth/login", json=body)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


def test_login_without_jwt_secret_says_not_configured():
    client = TestClient(create_app(Settings(_env_file=None)))

    response = login(client, "viewer", "viewer123")

    assert response.status_code == 503
    assert response.json() == {"code": "not_configured", "message": "JWT_SECRET is not set."}


def test_password_never_reaches_the_logs(client, logs):
    login(client, "analyst", "analyst123")
    login(client, "analyst", "a-wrong-password")

    text = "\n".join(logs.raw_lines)
    assert "analyst123" not in text
    assert "a-wrong-password" not in text
    assert logs.events("login_succeeded")[0]["role"] == "analyst"
    assert logs.events("login_failed")[0]["username"] == "analyst"


# --- current_user


@pytest.mark.parametrize(("username", "password"), DEMO_USERS)
def test_valid_token_gives_the_user(protected, username, password):
    token = login(protected, username, password).json()["access_token"]

    response = protected.get("/me", headers=bearer(token))

    assert response.status_code == 200
    assert response.json() == {"username": username, "role": username}


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},
        {"Authorization": "Basic dmlld2VyOnZpZXdlcjEyMw=="},
        {"Authorization": "Bearer not.a.jwt"},
        {"Authorization": "Token abc"},
    ],
)
def test_missing_or_malformed_header_is_unauthorized(protected, headers):
    assert_unauthorized(protected.get("/me", headers=headers))


def test_token_signed_with_another_secret_is_unauthorized(protected):
    forged = jwt.encode(
        {"sub": "viewer", "role": "admin", "exp": datetime.now(UTC) + timedelta(hours=1)},
        "some-other-secret-that-is-32-bytes-long!",
        algorithm="HS256",
    )

    assert_unauthorized(protected.get("/me", headers=bearer(forged)), "Invalid token")


def test_expired_token_is_unauthorized(protected, settings):
    an_hour_and_more_ago = datetime.now(UTC) - timedelta(minutes=settings.jwt_expire_minutes + 1)
    expired = create_access_token(User(username="viewer", role="viewer"), settings, an_hour_and_more_ago)

    assert_unauthorized(protected.get("/me", headers=bearer(expired)), "expired")


def test_unsigned_token_is_unauthorized(protected):
    unsigned = jwt.encode(
        {"sub": "admin", "role": "admin", "exp": datetime.now(UTC) + timedelta(hours=1)},
        key=None,
        algorithm="none",
    )

    assert_unauthorized(protected.get("/me", headers=bearer(unsigned)))


@pytest.mark.parametrize(
    "claims",
    [
        {"sub": "viewer", "role": "superuser"},
        {"sub": "viewer"},
        {"role": "viewer"},
    ],
)
def test_signed_token_with_bad_claims_is_unauthorized(protected, settings, claims):
    token = jwt.encode(
        {**claims, "exp": datetime.now(UTC) + timedelta(hours=1)},
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )

    assert_unauthorized(protected.get("/me", headers=bearer(token)))


def test_token_without_expiry_is_unauthorized(protected, settings):
    token = jwt.encode(
        {"sub": "viewer", "role": "viewer"}, settings.jwt_secret.get_secret_value(), "HS256"
    )

    assert_unauthorized(protected.get("/me", headers=bearer(token)))


def test_signed_in_user_is_on_request_log_lines(protected, logs):
    token = login(protected, "analyst", "analyst123").json()["access_token"]

    protected.get("/me", headers=bearer(token))

    me_line = [line for line in logs.events("request") if line["path"] == "/me"][0]
    assert me_line["user"] == "analyst"
    assert me_line["role"] == "analyst"
