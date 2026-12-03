from collections.abc import Iterator

import pytest

from components.approval import action_label, decide, run_resume
from events import (
    ActivityEvent,
    ApiError,
    ErrorEvent,
    Event,
    FinalEvent,
    InterruptEvent,
    TokenEvent,
)
from mock_client import MockClient
from state import init_state
from stream import Message, send_prompt

INTERRUPT = InterruptEvent(
    action="reindex_documents", args={"namespaces": ["public"]}, thread_id="t"
)


class FakeClient:
    token = "fake"

    def __init__(self, *events: Event, raises: ApiError | None = None) -> None:
        self.events = events
        self.raises = raises
        self.resumes: list[tuple[str, bool]] = []

    def resume(self, thread_id: str, approved: bool) -> Iterator[Event]:
        self.resumes.append((thread_id, approved))
        yield from self.events
        if self.raises:
            raise self.raises


@pytest.fixture
def state() -> dict:
    session: dict = {}
    init_state(session)
    session["token"] = "fake"
    session["messages"] = [Message(role="user", content="reindex documents")]
    session["pending_interrupt"] = INTERRUPT
    return session


# --- decide


@pytest.mark.parametrize("approved", [True, False])
def test_decide_records_the_choice_and_clears_the_interrupt(state, approved):
    decide(state, approved)

    assert state["resume_decision"] is approved
    assert state["pending_interrupt"] is None


def test_decide_without_a_pending_interrupt_is_a_no_op(state):
    state["pending_interrupt"] = None

    decide(state, True)

    assert state["resume_decision"] is None


# --- run_resume


def test_run_resume_uses_the_current_thread_then_clears_the_decision(state):
    client = FakeClient(TokenEvent(text="Done."), FinalEvent(answer="Done.", run_id="r"))
    decide(state, True)

    list(run_resume(state, client))

    assert client.resumes == [(state["thread_id"], True)]
    assert state["resume_decision"] is None
    assert state["messages"][-1].content == "Done."
    assert state["messages"][-1].prompt == "reindex documents"


def test_run_resume_sends_a_rejection(state):
    client = FakeClient(FinalEvent(answer="Cancelled.", run_id="r"))
    decide(state, False)

    list(run_resume(state, client))

    assert client.resumes == [(state["thread_id"], False)]


def test_run_resume_without_a_decision_does_nothing(state):
    client = FakeClient()

    assert list(run_resume(state, client)) == []
    assert client.resumes == []


def test_decision_is_cleared_even_if_the_stream_fails(state):
    client = FakeClient(raises=ApiError("unreachable", "Could not reach the server."))
    decide(state, True)

    list(run_resume(state, client))

    assert state["resume_decision"] is None
    assert state["messages"][-1].error.code == "unreachable"


def test_resume_keeps_the_activity_log(state):
    from datetime import UTC, datetime

    waiting = ActivityEvent(
        node="hitl", status="running", detail={"action": "x"}, ts=datetime.now(UTC)
    )
    state["activity"] = [waiting]
    done = waiting.model_copy(update={"status": "done", "detail": {"decision": "approved"}})
    decide(state, True)

    list(run_resume(state, FakeClient(done, FinalEvent(answer="ok", run_id="r"))))

    (row,) = state["activity"]
    assert row.status == "done"
    assert row.detail == {"action": "x", "decision": "approved"}


def test_resume_error_event_is_kept(state):
    error = ErrorEvent(code="invalid_request", message="There is no pending action.")
    decide(state, True)

    list(run_resume(state, FakeClient(error)))

    assert state["messages"][-1].error == error


# --- against the mock


@pytest.mark.parametrize(
    ("approved", "start"), [(True, "Approved and done."), (False, "Cancelled:")]
)
def test_mock_admin_flow_end_to_end(approved, start):
    session: dict = {}
    init_state(session)
    client = MockClient(stream_delay=0)
    session["token"] = client.login("admin", "admin123").token

    list(send_prompt(session, client, "reindex documents"))
    assert session["pending_interrupt"].action == "reindex_documents"
    decide(session, approved)
    list(run_resume(session, client))

    assert session["pending_interrupt"] is None
    assert session["messages"][-1].content.startswith(start)
    hitl = [row for row in session["activity"] if row.node == "hitl"]
    assert [row.status for row in hitl] == ["done"]


def test_action_labels():
    assert action_label("reindex_documents") == "Reindex the knowledge base"
    assert action_label("purge_cache") == "Purge cache"
