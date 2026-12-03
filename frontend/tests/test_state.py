import uuid

import state
from state import AUTH_KEYS, CONVERSATION_KEYS, init_state, logout, reset_conversation


def signed_in_with_history() -> dict:
    session: dict = {}
    init_state(session)
    session.update(
        token="mock.analyst.abc",
        username="analyst",
        role="analyst",
        messages=[{"role": "user", "content": "hi"}],
        activity=[{"node": "supervisor"}],
        pending_interrupt={"action": "reindex_documents"},
        resume_decision=True,
        last_trace_url="https://smith.example/run/1",
    )
    return session


# --- init_state


def test_init_state_sets_every_key():
    session: dict = {}

    init_state(session)

    assert set(session) == {*AUTH_KEYS, *CONVERSATION_KEYS, "flash"}
    assert all(session[key] is None for key in AUTH_KEYS)
    assert session["messages"] == []
    assert session["activity"] == []
    assert session["pending_interrupt"] is None
    assert session["flash"] is None
    uuid.UUID(session["thread_id"])


def test_init_state_twice_keeps_existing_values():
    session = signed_in_with_history()
    before = dict(session)

    init_state(session)

    assert session == before


def test_init_state_fills_only_missing_keys():
    session = {"token": "kept"}

    init_state(session)

    assert session["token"] == "kept"
    assert session["messages"] == []


def test_sessions_do_not_share_lists():
    first: dict = {}
    second: dict = {}
    init_state(first)
    init_state(second)

    first["messages"].append("hello")

    assert second["messages"] == []
    assert first["thread_id"] != second["thread_id"]


# --- reset_conversation


def test_reset_conversation_starts_a_new_thread_and_keeps_the_login():
    session = signed_in_with_history()
    old_thread = session["thread_id"]

    reset_conversation(session)

    assert session["thread_id"] != old_thread
    assert session["messages"] == []
    assert session["activity"] == []
    assert session["pending_interrupt"] is None
    assert session["resume_decision"] is None
    assert session["last_trace_url"] is None
    assert session["token"] == "mock.analyst.abc"
    assert session["username"] == "analyst"
    assert session["role"] == "analyst"


def test_reset_conversation_gives_fresh_lists():
    session = signed_in_with_history()
    old_messages = session["messages"]

    reset_conversation(session)

    assert session["messages"] is not old_messages
    assert old_messages == [{"role": "user", "content": "hi"}]


# --- logout


def test_logout_clears_the_login_and_sets_the_flash():
    session = signed_in_with_history()

    logout(session, "Your session has expired. Please sign in again.")

    assert session["token"] is None
    assert session["username"] is None
    assert session["role"] is None
    assert session["flash"] == "Your session has expired. Please sign in again."


def test_logout_clears_the_conversation():
    session = signed_in_with_history()
    old_thread = session["thread_id"]

    logout(session, "bye")

    assert session["messages"] == []
    assert session["pending_interrupt"] is None
    assert session["thread_id"] != old_thread


def test_logout_without_a_reason_still_sets_a_flash():
    session = signed_in_with_history()

    logout(session)

    assert session["flash"]


def test_new_thread_id_is_a_uuid():
    uuid.UUID(state.new_thread_id())
