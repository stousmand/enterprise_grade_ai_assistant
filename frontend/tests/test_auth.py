import pytest

from api_client import ApiClient, Session
from auth import SESSION_EXPIRED, handle_api_error, handle_login, make_client, session_client
from config import Settings
from events import ApiError
from mock_client import MockClient
from state import init_state


def settings(use_mock: bool) -> Settings:
    return Settings(_env_file=None, use_mock_api=use_mock, mock_stream_delay=0)


@pytest.fixture
def state() -> dict:
    session: dict = {}
    init_state(session)
    return session


class FailingClient:
    """A client whose login always raises the given error."""

    token = None

    def __init__(self, error: ApiError) -> None:
        self.error = error
        self.calls = 0

    def login(self, username: str, password: str) -> Session:
        self.calls += 1
        raise self.error


# --- make_client


def test_make_client_gives_the_mock_in_mock_mode():
    client = make_client(settings(use_mock=True), "mock.viewer.abc")

    assert isinstance(client, MockClient)
    assert client.token == "mock.viewer.abc"
    assert client.stream_delay == 0


def test_make_client_gives_the_api_client_otherwise():
    client = make_client(settings(use_mock=False), "jwt-token")

    assert isinstance(client, ApiClient)
    assert client.token == "jwt-token"


def test_make_client_without_a_token():
    assert make_client(settings(use_mock=True)).token is None
    assert make_client(settings(use_mock=False)).token is None


# --- handle_login


@pytest.mark.parametrize("username", ["viewer", "analyst", "admin"])
def test_login_stores_token_username_role_and_client(state, username):
    client = MockClient(stream_delay=0)

    error = handle_login(state, client, username, f"{username}123")

    assert error is None
    assert state["token"] == client.token
    assert state["username"] == username
    assert state["role"] == username
    assert state["client"] is client


def test_login_clears_the_flash(state):
    state["flash"] = SESSION_EXPIRED

    handle_login(state, MockClient(stream_delay=0), "viewer", "viewer123")

    assert state["flash"] is None


def test_login_trims_the_username(state):
    assert handle_login(state, MockClient(stream_delay=0), "  analyst ", "analyst123") is None
    assert state["username"] == "analyst"


def test_wrong_password_returns_a_message_and_leaves_state_alone(state):
    before = dict(state)

    error = handle_login(state, MockClient(stream_delay=0), "viewer", "wrong")

    assert error == "Invalid username or password."
    assert state == before


@pytest.mark.parametrize(
    ("code", "message", "expected"),
    [
        ("unreachable", "Could not reach the server.", "Sign-in failed: Could not reach the server."),
        ("rate_limited", "Please wait 12 seconds.", "Sign-in failed: Please wait 12 seconds."),
    ],
)
def test_other_login_errors_are_shown_and_leave_state_alone(state, code, message, expected):
    before = dict(state)

    error = handle_login(state, FailingClient(ApiError(code, message)), "viewer", "viewer123")

    assert error == expected
    assert state == before


@pytest.mark.parametrize(("username", "password"), [("", "pw"), ("   ", "pw"), ("viewer", "")])
def test_empty_fields_are_refused_without_calling_the_client(state, username, password):
    client = FailingClient(ApiError("unauthorized"))

    assert handle_login(state, client, username, password) == "Enter a username and password."
    assert client.calls == 0
    assert state["token"] is None


# --- handle_api_error


def signed_in(state: dict) -> dict:
    handle_login(state, MockClient(stream_delay=0), "analyst", "analyst123")
    state["messages"] = [{"role": "user", "content": "hi"}]
    return state


def test_unauthorized_logs_out_and_sets_the_flash(state):
    signed_in(state)

    assert handle_api_error(state, ApiError("unauthorized", "expired")) is True

    assert state["token"] is None
    assert state["role"] is None
    assert state["client"] is None
    assert state["messages"] == []
    assert state["flash"] == SESSION_EXPIRED


@pytest.mark.parametrize(
    "code", ["forbidden", "rate_limited", "unreachable", "timeout", "bad_response"]
)
def test_other_errors_do_not_log_out(state, code):
    signed_in(state)
    before = dict(state)

    assert handle_api_error(state, ApiError(code, "nope")) is False
    assert state == before


# --- session_client


def test_session_client_is_kept_across_reruns(state):
    signed_in(state)
    config = settings(use_mock=True)

    first = session_client(state, config)

    assert first is state["client"]
    assert session_client(state, config) is first


def test_session_client_is_rebuilt_when_the_token_changes(state):
    signed_in(state)
    old = state["client"]
    state["token"] = "mock.viewer.other"

    client = session_client(state, settings(use_mock=True))

    assert client is not old
    assert client.token == "mock.viewer.other"


def test_session_client_follows_the_mode(state):
    state["token"] = "jwt"

    assert isinstance(session_client(state, settings(use_mock=False)), ApiClient)
