"""Login, the per-session client, and what a 401 does (spec §3.1, §6).

Pure functions over a session-state mapping, so `app.py` stays thin and the
logic is tested without a Streamlit runtime.
"""

from api_client import ApiClient, Client
from config import Settings
from events import ApiError
from mock_client import MockClient
from state import State, logout

SESSION_EXPIRED = "Your session has expired. Please sign in again."


def make_client(settings: Settings, token: str | None = None) -> Client:
    """The mock when `USE_MOCK_API=true`, otherwise the HTTP client."""
    if settings.use_mock_api:
        return MockClient.from_settings(settings, token)
    return ApiClient.from_settings(settings, token)


def session_client(state: State, settings: Settings) -> Client:
    """The session's client, kept across reruns and rebuilt when the token changes.

    Keeping one instance matters for the mock: it holds thread memory and
    pending approvals in memory.
    """
    client = state.get("client")
    if client is None or client.token != state["token"]:
        client = make_client(settings, state["token"])
        state["client"] = client
    return client


def handle_login(state: State, client: Client, username: str, password: str) -> str | None:
    """Sign in. Returns None on success, or a message to show; state changes only on success."""
    username = username.strip()
    if not username or not password:
        return "Enter a username and password."
    try:
        session = client.login(username, password)
    except ApiError as error:
        if error.code == "unauthorized":
            return "Invalid username or password."
        return f"Sign-in failed: {error.message}"
    state.update(
        token=session.token,
        username=session.username,
        role=session.role,
        client=client,
        flash=None,
    )
    return None


def handle_api_error(state: State, error: ApiError) -> bool:
    """Log out on `unauthorized` and return True; other errors are left to the caller."""
    if error.code != "unauthorized":
        return False
    logout(state, SESSION_EXPIRED)
    return True
