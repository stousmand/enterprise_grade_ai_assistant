"""`POST /chat/stream` and the SSE event mapping (BE-11)."""

import asyncio
import functools
from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from langgraph.types import Interrupt, interrupt

from assistant.agents.events import ACTIVITY, TOKEN
from assistant.agents.nodes import agent_node, stubs
from assistant.agents.stream import NO_STREAM_TAG, to_events
from assistant.api.main import create_app
from assistant.config import RateLimit

import chat_helpers
from chat_helpers import (
    ADMIN,
    ANALYST,
    activity_nodes,
    answer_text,
    bearer,
    chat,
    final,
    names,
    parse_sse,
    scripted_models,
)

# These tests cover the skeleton and the stream, so they run the stub nodes.
make_agent = functools.partial(chat_helpers.make_agent, nodes=stubs)

# Field names per event, as in frontend.md §5.
CONTRACT = {
    "token": {"text"},
    "activity": {"node", "status", "detail", "ts"},
    "interrupt": {"action", "args", "thread_id"},
    "final": {"answer", "citations", "run_id", "trace_url", "degraded"},
    "error": {"code", "message", "retry_after"},
}


@pytest.fixture
def chat_client(settings) -> TestClient:
    agent = make_agent(settings, models=scripted_models(smart="The window is 60 days."))
    return TestClient(create_app(settings, agent=agent))


# --- the stream


def test_stream_has_activity_then_tokens_then_one_final(chat_client, settings):
    events = chat(chat_client, settings, "How long is the dispute window?")

    order = names(events)
    first_token = order.index("token")
    assert set(order[:first_token]) == {"activity"}
    assert order.count("final") == 1 and order[-1] == "final"
    assert activity_nodes(events, "done") == [
        "input_guard",
        "supervisor",
        "retrieval_agent",
        "response_agent",
        "validator",
    ]
    assert answer_text(events) == "The window is 60 days."
    assert final(events)["answer"] == "The window is 60 days."


def test_every_event_matches_the_contract(chat_client, settings):
    events = chat(chat_client, settings, "hi")

    for event in events:
        assert set(event.data) == CONTRACT[event.event], event
    for event in events:
        if event.event == "activity":
            assert event.data["status"] in {"running", "done", "failed", "degraded"}
            assert datetime.fromisoformat(event.data["ts"]).tzinfo is not None
            assert isinstance(event.data["detail"], dict)
    data = final(events)
    assert data["citations"] == [] and data["degraded"] is False
    assert len(data["run_id"]) == 36  # a UUID


def test_each_run_has_its_own_run_id(chat_client, settings):
    first = final(chat(chat_client, settings, "one"))["run_id"]
    second = final(chat(chat_client, settings, "two"))["run_id"]
    assert first != second


def test_same_thread_keeps_the_conversation(settings):
    agent = make_agent(settings, models=scripted_models())
    client = TestClient(create_app(settings, agent=agent))
    chat(client, settings, "first", "t1")
    chat(client, settings, "second", "t1")

    history = asyncio.run(agent.history(ANALYST, "t1"))
    assert [m.text for m in history["messages"]] == [
        "first",
        "A scripted answer.",
        "second",
        "A scripted answer.",
    ]


# --- auth, rate limit, validation


def test_no_token_gives_401(chat_client):
    response = chat_client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"})
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"


def test_going_over_the_rate_limit_gives_429(settings):
    tight = settings.model_copy(
        update={"rate_limit_analyst": RateLimit(capacity=1, refill_seconds=60)}
    )
    client = TestClient(create_app(tight, agent=make_agent(tight, scripted_models())))
    chat(client, tight, "first")

    response = client.post(
        "/chat/stream", json={"message": "again", "thread_id": "t1"}, headers=bearer(tight, ANALYST)
    )
    assert response.status_code == 429
    assert response.json()["code"] == "rate_limited"
    assert int(response.headers["Retry-After"]) >= 1


@pytest.mark.parametrize(
    "body",
    [
        {"message": "", "thread_id": "t1"},
        {"message": "hi"},
        {"message": "hi", "thread_id": "has spaces"},
        {"message": "hi", "thread_id": "x" * 129},
    ],
)
def test_bad_bodies_give_422(chat_client, settings, body):
    response = chat_client.post("/chat/stream", json=body, headers=bearer(settings, ANALYST))
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


def test_without_an_agent_the_route_says_not_ready(settings):
    client = TestClient(create_app(settings))  # no lifespan, no agent
    response = client.post(
        "/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=bearer(settings, ANALYST)
    )
    assert response.status_code == 503
    assert response.json()["code"] == "not_configured"


# --- failures never break the stream


def stub_nodes(**overrides):
    nodes = SimpleNamespace(**{name: getattr(stubs, name) for name in dir(stubs)})
    for name, fn in overrides.items():
        setattr(nodes, name, fn)
    return nodes


def test_a_node_exception_is_reported_and_the_stream_still_ends_with_final(settings):
    @agent_node("retrieval_agent")
    async def boom(state, runtime):
        raise RuntimeError("down")

    agent = make_agent(settings, scripted_models(), nodes=stub_nodes(retrieval_agent=boom))
    events = chat(TestClient(create_app(settings, agent=agent)), settings, "hi")

    assert "retrieval_agent" in activity_nodes(events, "failed")
    assert names(events)[-1] == "final"


def test_an_unexpected_crash_ends_with_an_error_event(settings):
    async def crash(state, runtime):
        raise RuntimeError("secret detail")

    agent = make_agent(settings, scripted_models(), nodes=stub_nodes(validator=crash))
    events = chat(TestClient(create_app(settings, agent=agent)), settings, "hi")

    assert names(events)[-1] == "error"
    assert events[-1].data["code"] == "internal_error"
    assert "secret detail" not in events[-1].data["message"]


# --- interrupts


def test_an_interrupt_becomes_an_interrupt_event_and_no_final(settings):
    @agent_node("tool_agent")
    async def asks(state, runtime):
        interrupt({"action": "reindex_documents", "args": {"namespaces": ["public"]}})
        return {}

    @agent_node("supervisor")
    async def to_tools(state, runtime):
        return {"intent": "tool_task"}

    nodes = stub_nodes(tool_agent=asks, supervisor=to_tools)
    agent = make_agent(settings, scripted_models(), nodes=nodes)
    client = TestClient(create_app(settings, agent=agent))
    events = chat(client, settings, "reindex please", thread_id="t9", user=ADMIN)

    assert names(events)[-1] == "interrupt"
    assert events[-1].data == {
        "action": "reindex_documents",
        "args": {"namespaces": ["public"]},
        "thread_id": "t9",
    }
    assert "final" not in names(events)


# --- the mapping itself


def test_to_events_maps_custom_chunks():
    activity = {"node": "x", "status": "done", "detail": {}, "ts": "2026-12-03T10:00:00+00:00"}
    (event,) = to_events("custom", {ACTIVITY: activity}, "t")
    assert event.name == "activity" and event.node == "x"
    (event,) = to_events("custom", {TOKEN: "hi"}, "t")
    assert event.name == "token" and event.text == "hi"
    assert to_events("custom", {"other": 1}, "t") == []


def test_only_the_response_agents_llm_tokens_stream():
    chunk = AIMessageChunk(content="secret routing thoughts")
    assert to_events("messages", (chunk, {"langgraph_node": "supervisor"}), "t") == []
    assert to_events("messages", (chunk, {"langgraph_node": "validator"}), "t") == []
    hidden = {"langgraph_node": "response_agent", "tags": [NO_STREAM_TAG]}
    assert to_events("messages", (chunk, hidden), "t") == []
    (event,) = to_events("messages", (chunk, {"langgraph_node": "response_agent"}), "t")
    assert event.text == "secret routing thoughts"


def test_to_events_maps_interrupts():
    pending = Interrupt(value={"action": "view_audit_log", "args": {"limit": 5}})
    (event,) = to_events("updates", {"__interrupt__": (pending,)}, "t3")
    assert (event.action, event.args, event.thread_id) == ("view_audit_log", {"limit": 5}, "t3")
    assert to_events("updates", {"supervisor": {"intent": "simple_qa"}}, "t") == []


def test_parse_sse_reads_frames_and_skips_pings():
    body = "event: token\r\ndata: {\"text\": \"a\"}\r\n\r\n: ping\r\n\r\n"
    (event,) = parse_sse(body)
    assert (event.event, event.data) == ("token", {"text": "a"})


# --- the real app, built by its lifespan, with no keys at all


def test_the_lifespan_builds_a_working_agent_without_keys(settings):
    offline = settings.model_copy(update={"anthropic_api_key": None, "pinecone_api_key": None})
    with TestClient(create_app(offline)) as client:
        events = chat(client, offline, "How long do customers have to dispute a card payment?")

    data = final(events)
    assert names(events)[-1] == "final"
    assert data["degraded"] is True  # local BM25 and no model
    assert data["answer"].startswith("The language model is unavailable")
    assert data["citations"] and data["citations"][0]["doc_id"]
