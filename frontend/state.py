"""Session-state defaults, new conversation and logout (spec §7).

Every function takes the state as a mutable mapping, so it works with
`st.session_state` in the app and with a plain dict in tests.
"""

import uuid
from collections.abc import MutableMapping
from typing import Any

State = MutableMapping[str, Any]

# Who is signed in, and the client holding their token; cleared on logout.
AUTH_KEYS = ("token", "username", "role", "client")

# The current conversation; reset by "New conversation" and on logout.
CONVERSATION_KEYS = (
    "thread_id",
    "messages",
    "activity",
    "pending_interrupt",
    "resume_decision",
    "last_trace_url",
    "retry_prompt",
)


def new_thread_id() -> str:
    return str(uuid.uuid4())


def _conversation_defaults() -> dict[str, Any]:
    """Fresh values each call, so no two sessions share a list."""
    return {
        "thread_id": new_thread_id(),
        "messages": [],  # chat history: user and assistant turns
        "activity": [],  # activity events for the agent panel
        "pending_interrupt": None,  # InterruptEvent waiting for approve/reject
        "resume_decision": None,  # True/False once the user decides
        "last_trace_url": None,  # trace link of the latest run
        "retry_prompt": None,  # a failed prompt to send again (Retry)
    }


def defaults() -> dict[str, Any]:
    return {
        **dict.fromkeys(AUTH_KEYS),
        "flash": None,  # one-off notice for the login screen, e.g. why you were logged out
        **_conversation_defaults(),
    }


def init_state(state: State) -> None:
    """Set any missing key to its default; existing values are left alone."""
    for key, value in defaults().items():
        if key not in state:
            state[key] = value


def reset_conversation(state: State) -> None:
    """Start a new conversation on a new thread; the login is kept."""
    state.update(_conversation_defaults())


def logout(state: State, reason: str | None = None) -> None:
    """Sign out and clear the conversation; `reason` is shown on the login screen."""
    for key in AUTH_KEYS:
        state[key] = None
    reset_conversation(state)
    state["flash"] = reason or "You have been signed out."
