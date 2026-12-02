import re

import pytest

import mock_client
from api_client import Client
from config import Settings
from events import (
    ActivityEvent,
    ApiError,
    ErrorEvent,
    Event,
    FinalEvent,
    InterruptEvent,
    TokenEvent,
    parse_event,
)
from mock_client import DEMO_USERS, RESEARCH_BATCHES, MockClient, select_scenario

TERMINAL = (FinalEvent, ErrorEvent, InterruptEvent)


def assert_valid_stream(events: list[Event]) -> None:
    """Check a stream the way the UI relies on it; FE-5b reuses this for its scenarios.

    - every event survives an SSE round trip through `parse_event` (the contract)
    - exactly one terminal event (final, error or interrupt), and it comes last
    - tokens join up to `final.answer`, and every `[doc#chunk]` cited has a citation
    """
    assert events, "the stream was empty"
    for event in events:
        assert parse_event(event.name, event.model_dump_json()) == event

    terminal = [event for event in events if isinstance(event, TERMINAL)]
    assert len(terminal) == 1, f"expected one terminal event, got {terminal}"
    assert events[-1] is terminal[0]

    final = terminal[0]
    if isinstance(final, FinalEvent):
        assert "".join(e.text for e in events if isinstance(e, TokenEvent)) == final.answer
        cited = set(re.findall(r"\[([^\]#]+)#(\d+)\]", final.answer))
        available = {(c.doc_id, str(c.chunk_index)) for c in final.citations}
        assert cited <= available, f"answer cites {cited - available} without a citation"


def activities(events: list[Event], node: str | None = None) -> list[ActivityEvent]:
    return [
        e for e in events if isinstance(e, ActivityEvent) and (node is None or e.node == node)
    ]


@pytest.fixture
def client() -> MockClient:
    client = MockClient(stream_delay=0)
    client.login("analyst", "analyst123")
    return client


def ask(client: MockClient, message: str, thread_id: str = "thread-1") -> list[Event]:
    events = list(client.stream_chat(message, thread_id))
    assert_valid_stream(events)
    return events


# --- protocol and login


def test_satisfies_client_protocol():
    assert isinstance(MockClient(), Client)


def test_from_settings_uses_stream_delay():
    settings = Settings(_env_file=None, mock_stream_delay=0.2)

    assert MockClient.from_settings(settings).stream_delay == 0.2


@pytest.mark.parametrize("username", list(DEMO_USERS))
def test_demo_user_logs_in_with_their_role(username):
    client = MockClient(stream_delay=0)

    session = client.login(username, f"{username}123")

    assert session.username == username
    assert session.role == username
    assert client.token == session.token
    assert client.role == username


@pytest.mark.parametrize(
    ("username", "password"),
    [("analyst", "wrong"), ("analyst", "viewer123"), ("nobody", "nobody123")],
)
def test_bad_credentials_are_unauthorized(username, password):
    with pytest.raises(ApiError) as caught:
        MockClient().login(username, password)

    assert caught.value.code == "unauthorized"
    assert caught.value.status == 401


def test_role_survives_a_new_client_with_the_same_token():
    token = MockClient().login("admin", "admin123").token

    assert MockClient(token=token).role == "admin"


@pytest.mark.parametrize("token", [None, "", "garbage", "mock.superuser.abc", "real.admin.abc"])
def test_calls_without_a_valid_token_are_unauthorized(token):
    client = MockClient(stream_delay=0, token=token)

    for call in (
        lambda: list(client.stream_chat("hello", "t")),
        lambda: list(client.resume("t", True)),
        lambda: client.send_feedback("run", 1, None),
    ):
        with pytest.raises(ApiError) as caught:
            call()
        assert caught.value.code == "unauthorized"


# --- scenarios


def test_default_is_a_cited_rag_answer(client):
    events = ask(client, "How long do customers have to dispute a card payment?")

    nodes = {e.node for e in activities(events)}
    assert {"input_guard", "supervisor", "retrieval_agent", "validator", "response_agent"} <= nodes
    assert "research_agent" not in nodes
    final = events[-1]
    assert isinstance(final, FinalEvent)
    assert final.citations
    assert final.degraded is False


def test_retrieval_reports_the_roles_namespaces():
    for username, namespaces in mock_client.NAMESPACES.items():
        client = MockClient(stream_delay=0)
        client.login(username, f"{username}123")

        done = [e for e in activities(ask(client, "dispute policy"), "retrieval_agent")][-1]

        assert done.detail["namespaces"] == namespaces


@pytest.mark.parametrize(
    "message",
    ["Summarize this year's incidents", "What was the ROOT CAUSE?", "any outage last month"],
)
def test_research_keywords_run_rlm_with_plan_batches_and_aggregate(client, message):
    events = ask(client, message)

    steps = [e.detail["step"] for e in activities(events, "research_agent") if e.status == "done"]
    batches = [f"batch-{n}" for n in range(1, RESEARCH_BATCHES + 1)]
    assert steps == ["explore", "plan", *batches, "aggregate"]
    assert {e.node for e in activities(events)} >= {"supervisor", "validator", "response_agent"}
    assert "retrieval_agent" not in {e.node for e in activities(events)}
    assert events[-1].citations


def test_every_running_step_is_finished(client):
    for message in ("dispute policy", "summarize outages"):
        events = activities(ask(client, message, thread_id=message))
        running = [(e.node, e.detail.get("step")) for e in events if e.status == "running"]
        done = [(e.node, e.detail.get("step")) for e in events if e.status == "done"]
        assert all(step in done for step in running)


def test_tokens_join_to_the_final_answer(client):
    for message in ("dispute policy", "root cause of the outage"):
        events = ask(client, message, thread_id=message)
        tokens = [e.text for e in events if isinstance(e, TokenEvent)]

        assert len(tokens) > 5
        assert "".join(tokens) == events[-1].answer


def test_earlier_row_wins_when_two_keywords_match(monkeypatch):
    def first(turn):
        yield FinalEvent(answer="first", run_id="1")

    def second(turn):
        yield FinalEvent(answer="second", run_id="2")

    monkeypatch.setattr(
        mock_client,
        "SCENARIOS",
        [
            mock_client.Scenario("first", ("alpha",), first),
            mock_client.Scenario("second", ("beta",), second),
            *mock_client.SCENARIOS,
        ],
    )

    assert select_scenario("beta then alpha").name == "first"
    assert select_scenario("only beta").name == "second"
    assert select_scenario("neither").name == "rag_answer"


def test_default_scenario_is_last():
    assert mock_client.SCENARIOS[-1].keywords == ()


def test_each_run_gets_a_new_run_id(client):
    first = ask(client, "dispute policy", "a")[-1]
    second = ask(client, "dispute policy", "b")[-1]

    assert first.run_id != second.run_id


# --- memory


def test_follow_up_on_same_thread_names_the_earlier_topic(client):
    first = ask(client, "How long do customers have to dispute?", "thread-1")
    follow_up = ask(client, "And for business accounts?", "thread-1")

    assert activities(first, "memory") == []
    (memory,) = activities(follow_up, "memory")
    assert memory.detail["previous_topic"] == "How long do customers have to dispute?"
    assert memory.detail["turns"] == 1


def test_new_thread_has_no_memory(client):
    ask(client, "dispute policy", "thread-1")

    assert activities(ask(client, "dispute policy", "thread-2"), "memory") == []


def test_memory_names_the_most_recent_topic_and_trims_long_ones(client):
    long_question = "Explain " + "the dispute rules " * 10
    ask(client, "first question", "t")
    ask(client, long_question, "t")

    (memory,) = activities(ask(client, "third", "t"), "memory")

    assert memory.detail["turns"] == 2
    assert memory.detail["previous_topic"].endswith("...")
    assert len(memory.detail["previous_topic"]) == 60


# --- streaming delay, resume and feedback


def test_stream_delay_is_applied_between_tokens(monkeypatch):
    sleeps = []
    monkeypatch.setattr(mock_client.time, "sleep", sleeps.append)
    client = MockClient(stream_delay=0.05)
    client.login("viewer", "viewer123")

    events = list(client.stream_chat("dispute policy", "t"))

    assert sleeps == [0.05] * sum(isinstance(e, TokenEvent) for e in events)


def test_zero_delay_never_sleeps(monkeypatch, client):
    monkeypatch.setattr(mock_client.time, "sleep", pytest.fail)

    ask(client, "dispute policy")


def test_resume_without_a_pending_action_is_one_error(client):
    events = list(client.resume("thread-1", approved=True))

    assert_valid_stream(events)
    assert len(events) == 1
    assert isinstance(events[0], ErrorEvent)


def test_feedback_is_recorded(client):
    run_id = ask(client, "dispute policy")[-1].run_id

    client.send_feedback(run_id, 1, "Clear answer")
    client.send_feedback(run_id, 0, None)

    assert [(f.run_id, f.score, f.comment) for f in client.feedback] == [
        (run_id, 1, "Clear answer"),
        (run_id, 0, None),
    ]


@pytest.mark.parametrize("score", [-1, 2, 5])
def test_feedback_score_must_be_0_or_1(client, score):
    with pytest.raises(ApiError) as caught:
        client.send_feedback("run", score, None)

    assert caught.value.code == "invalid_request"
    assert client.feedback == []


# --- the helper itself, so a broken stream can't slip past it


@pytest.mark.parametrize(
    "events",
    [
        [],
        [TokenEvent(text="hi")],
        [FinalEvent(answer="hi", run_id="1"), TokenEvent(text="hi")],
        [TokenEvent(text="hi"), FinalEvent(answer="hello", run_id="1")],
        [TokenEvent(text="x [D#1]"), FinalEvent(answer="x [D#1]", run_id="1")],
        [ErrorEvent(code="a", message="a"), ErrorEvent(code="b", message="b")],
    ],
)
def test_assert_valid_stream_rejects_broken_streams(events):
    with pytest.raises(AssertionError):
        assert_valid_stream(events)
