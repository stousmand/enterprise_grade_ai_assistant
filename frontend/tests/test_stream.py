from collections.abc import Iterator
from datetime import UTC, datetime

import pytest

import stream
from auth import SESSION_EXPIRED
from events import (
    ActivityEvent,
    ApiError,
    Citation,
    ErrorEvent,
    Event,
    FinalEvent,
    InterruptEvent,
    TokenEvent,
)
from mock_client import MockClient
from state import init_state
from stream import Message, Turn, apply_event, send_prompt

CITATION = Citation(doc_id="POL-1", chunk_index=0, title="Policy", excerpt="60 days")


def activity(node: str, status: str = "done", **detail) -> ActivityEvent:
    return ActivityEvent(node=node, status=status, detail=detail, ts=datetime.now(UTC))


class FakeClient:
    """Replays scripted events and records every call; optionally raises after them."""

    token = "fake"

    def __init__(self, *events: Event, raises: ApiError | None = None) -> None:
        self.events = events
        self.raises = raises
        self.calls: list[tuple[str, str]] = []

    def stream_chat(self, message: str, thread_id: str) -> Iterator[Event]:
        self.calls.append((message, thread_id))
        yield from self.events
        if self.raises:
            raise self.raises


def answer(text: str = "Sixty days.", **final) -> tuple[Event, ...]:
    tokens = [TokenEvent(text=word) for word in text.split(" ") if word]
    tokens = [TokenEvent(text=t.text + " ") for t in tokens[:-1]] + tokens[-1:]
    return (*tokens, FinalEvent(answer=text, run_id="run-1", **final))


@pytest.fixture
def state() -> dict:
    session: dict = {}
    init_state(session)
    session["token"] = "fake"
    return session


def run(state: dict, client, prompt: str = "How long?") -> list[tuple[Event, str, bool]]:
    """(event, answer so far, done) at each yield; the turn object itself is reused."""
    return [(t.event, t.answer, t.done) for t in send_prompt(state, client, prompt)]


# --- apply_event


def test_tokens_accumulate_in_order(state):
    turn = Turn(prompt="q")

    for text in ("Sixty ", "days", "."):
        apply_event(turn, state, TokenEvent(text=text))

    assert turn.answer == "Sixty days."
    assert state["messages"] == []
    assert not turn.done


def test_final_appends_the_assistant_message_and_sets_the_trace(state):
    turn = Turn(prompt="How long?")
    final = FinalEvent(
        answer="Sixty days [POL-1#0].",
        citations=[CITATION],
        run_id="run-7",
        trace_url="https://smith.example/r/run-7",
        degraded=True,
    )

    apply_event(turn, state, final)

    assert state["messages"] == [
        Message(
            role="assistant",
            content="Sixty days [POL-1#0].",
            citations=[CITATION],
            run_id="run-7",
            trace_url="https://smith.example/r/run-7",
            degraded=True,
            prompt="How long?",
        )
    ]
    assert state["last_trace_url"] == "https://smith.example/r/run-7"
    assert turn.done


def test_final_text_wins_over_streamed_tokens(state):
    turn = Turn(prompt="q", answer="partial")

    apply_event(turn, state, FinalEvent(answer="the full answer", run_id="r"))

    assert state["messages"][-1].content == "the full answer"


def test_interrupt_sets_pending_interrupt(state):
    turn = Turn(prompt="reindex")
    interrupt = InterruptEvent(action="reindex_documents", args={"x": 1}, thread_id="t")

    apply_event(turn, state, interrupt)

    assert state["pending_interrupt"] == interrupt
    assert state["messages"] == []
    assert turn.done


def test_activity_is_passed_to_merge_activity(state, monkeypatch):
    calls = []

    def fake_merge(log, event):
        calls.append((log, event))
        return [*log, "merged"]

    monkeypatch.setattr(stream, "merge_activity", fake_merge)
    event = activity("supervisor", intent="simple_qa")

    apply_event(Turn(prompt="q"), state, event)

    assert calls == [([], event)]
    assert state["activity"] == ["merged"]


def test_error_event_keeps_partial_answer_error_and_prompt(state):
    turn = Turn(prompt="Who owns it?")
    for text in ("One ", "two ", "three "):
        apply_event(turn, state, TokenEvent(text=text))
    error = ErrorEvent(code="forbidden", message="You don't have access to this action.")

    apply_event(turn, state, error)

    (message,) = state["messages"]
    assert message.role == "assistant"
    assert message.content == "One two three "
    assert message.error == error
    assert message.prompt == "Who owns it?"
    assert turn.done


def test_apply_event_records_the_latest_event(state):
    turn = Turn(prompt="q")
    event = TokenEvent(text="hi")

    apply_event(turn, state, event)

    assert turn.event is event


# --- send_prompt


def test_send_prompt_appends_the_user_message_and_uses_the_thread(state):
    client = FakeClient(*answer())

    run(state, client, "How long?")

    assert client.calls == [("How long?", state["thread_id"])]
    assert state["messages"][0] == Message(role="user", content="How long?")
    assert state["messages"][1].content == "Sixty days."


def test_two_prompts_use_the_same_thread(state):
    client = FakeClient(*answer())

    run(state, client, "first")
    run(state, client, "second")

    assert [thread for _, thread in client.calls] == [state["thread_id"]] * 2
    assert [m.role for m in state["messages"]] == ["user", "assistant", "user", "assistant"]


def test_send_prompt_yields_the_turn_after_every_event(state):
    events = (activity("supervisor"), *answer("a b c"))

    steps = run(state, FakeClient(*events))

    assert [event for event, _, _ in steps] == list(events)
    assert [answer for _, answer, _ in steps[1:4]] == ["a ", "a b ", "a b c"]
    assert [done for _, _, done in steps] == [False] * 4 + [True]


def test_send_prompt_starts_a_fresh_activity_log_and_clears_the_approval(state):
    state["activity"] = [activity("old")]
    state["pending_interrupt"] = InterruptEvent(action="reindex_documents", thread_id="t")

    run(state, FakeClient(activity("supervisor"), *answer()))

    assert [e.node for e in state["activity"]] == ["supervisor"]
    assert state["pending_interrupt"] is None


def test_dropped_stream_keeps_the_partial_answer(state):
    client = FakeClient(
        TokenEvent(text="Customers "),
        TokenEvent(text="can "),
        raises=ApiError("unreachable", "Could not reach the server."),
    )

    steps = run(state, client, "dispute?")

    message = state["messages"][-1]
    assert message.content == "Customers can "
    assert message.error.code == "unreachable"
    assert message.prompt == "dispute?"
    assert steps[-1][2]


def test_rate_limit_keeps_retry_after(state):
    client = FakeClient(raises=ApiError("rate_limited", "Wait 12 seconds.", retry_after=12))

    run(state, client)

    assert state["messages"][-1].error.retry_after == 12


def test_unauthorized_logs_out(state):
    client = FakeClient(raises=ApiError("unauthorized", "expired"))

    run(state, client)

    assert state["token"] is None
    assert state["messages"] == []
    assert state["flash"] == SESSION_EXPIRED


def test_stream_ending_without_a_final_is_an_error(state):
    run(state, FakeClient(TokenEvent(text="half")))

    message = state["messages"][-1]
    assert message.content == "half"
    assert message.error.code == "bad_response"


# --- against the mock client


@pytest.fixture
def mock_state() -> tuple[dict, MockClient]:
    session: dict = {}
    init_state(session)
    client = MockClient(stream_delay=0)
    session["token"] = client.login("admin", "admin123").token
    return session, client


def test_mock_answer_matches_its_tokens(mock_state):
    session, client = mock_state

    steps = run(session, client, "dispute policy")

    final = session["messages"][-1]
    assert final.citations
    assert final.trace_url == session["last_trace_url"]
    streamed = [answer for event, answer, _ in steps if isinstance(event, TokenEvent)]
    assert len(streamed) > 5
    assert streamed[-1] == final.content


def test_mock_follow_up_has_a_memory_activity(mock_state):
    session, client = mock_state

    run(session, client, "dispute policy")
    run(session, client, "and for businesses?")

    memory = [e for e in session["activity"] if e.node == "memory"]
    assert memory[0].detail["previous_topic"] == "dispute policy"


def test_mock_admin_action_waits_for_approval(mock_state):
    session, client = mock_state

    run(session, client, "reindex the documents")

    assert session["pending_interrupt"].action == "reindex_documents"
    assert [m.role for m in session["messages"]] == ["user"]
