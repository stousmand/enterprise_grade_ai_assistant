"""BE-21: retries, the LLM fallback chain, FAULT_* flags and /health."""

import pytest
from fastapi.testclient import TestClient
from fastmcp import Client

from assistant import resilience
from assistant.agents.llm import resilient
from assistant.agents.nodes.response import NO_MODEL_INTRO
from assistant.api.main import create_app
from assistant.mcp_server.server import mcp
from assistant.resilience import Health, InjectedFault, call_with_retries, is_transient
from assistant.retrieval import fallback_bm25
from assistant.retrieval.fallback_bm25 import FallbackStore, LocalBM25Store
from assistant.tools.mcp_client import MCPClient
from chat_helpers import (
    ANALYST,
    FakeStore,
    chat,
    final,
    make_agent,
    make_chunk,
    scripted_models,
)
from fake_llm import replies

CHUNKS = [
    make_chunk("POL-001", text="Annual leave is 25 days a year."),
    make_chunk("RUN-001", text="Database failover takes ten minutes."),
    make_chunk("ARC-001", text="The gateway calls the fraud service."),
]


def failing(times, error=ConnectionError("blip")):
    """An async function that raises `error` `times` times, then returns "ok"."""
    calls = []

    async def fn():
        calls.append(1)
        if len(calls) <= times:
            raise error
        return "ok"

    return fn, calls


class FlakyStore(FakeStore):
    """A primary store that fails its first `failures` searches."""

    def __init__(self, chunks, failures, error=None):
        super().__init__(chunks)
        self.failures = failures
        self.error = error or ConnectionError("pinecone blip")

    async def search(self, *args, **kwargs):
        if self.failures:
            self.failures -= 1
            self.searches.append({"failed": True})
            raise self.error
        return await super().search(*args, **kwargs)


# --- retries


async def test_a_transient_error_is_retried_and_then_succeeds():
    fn, calls = failing(2)

    assert await call_with_retries("thing", fn) == "ok"
    assert len(calls) == 3


async def test_retries_stop_after_the_last_attempt():
    fn, calls = failing(5)

    with pytest.raises(ConnectionError):
        await call_with_retries("thing", fn)
    assert len(calls) == resilience.ATTEMPTS


async def test_a_permanent_error_is_not_retried():
    fn, calls = failing(1, ValueError("bad request"))

    with pytest.raises(ValueError):
        await call_with_retries("thing", fn)
    assert len(calls) == 1


class StatusError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code


class OverloadedError(Exception):
    pass


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (TimeoutError(), True),
        (ConnectionError(), True),
        (InjectedFault("FAULT_LLM"), True),
        (StatusError(429), True),
        (StatusError(503), True),
        (StatusError(529), True),
        (StatusError(400), False),
        (StatusError(401), False),
        (OverloadedError(), True),
        (ValueError(), False),
    ],
)
def test_which_errors_are_transient(exc, expected):
    assert is_transient(exc) is expected


def test_backoff_doubles_up_to_a_cap(monkeypatch):
    monkeypatch.setattr(resilience, "BACKOFF_SECONDS", 0.25)

    assert [resilience.backoff(n) for n in (1, 2, 3, 5)] == [0.25, 0.5, 1.0, 2.0]


async def test_the_llm_is_retried_on_a_transient_error(settings):
    models = resilient(
        scripted_models(smart=replies(ConnectionError("blip"), "Recovered.")), settings
    )

    reply = await models.smart.ainvoke("hi")

    assert reply.text == "Recovered."
    assert len(models.smart.inner.calls) == 2


async def test_a_streaming_llm_call_is_retried_before_its_first_token(settings):
    models = resilient(
        scripted_models(smart=replies(ConnectionError("blip"), "Recovered now.")), settings
    )

    text = "".join([chunk.text async for chunk in models.smart.astream("hi")])

    assert text == "Recovered now."
    assert len(models.smart.inner.calls) == 2


async def test_the_llm_is_not_retried_on_a_permanent_error(settings):
    models = resilient(scripted_models(smart=replies(ValueError("bad"), "x")), settings)

    with pytest.raises(ValueError):
        await models.smart.ainvoke("hi")
    assert len(models.smart.inner.calls) == 1


def test_the_wrapper_binds_tools_through_the_inner_model(settings):
    models = resilient(scripted_models(), settings)

    models.smart.bind_tools([{"name": "knowledge_search", "description": "", "input_schema": {}}])

    assert models.smart.inner.bound == [["knowledge_search"]]


async def test_pinecone_is_retried_once_within_the_timeout():
    primary = FlakyStore(CHUNKS, failures=1)
    store = FallbackStore(primary, LocalBM25Store(CHUNKS))

    result = await store.search("leave", ANALYST)

    assert result.degraded is False
    assert len(primary.searches) == 2


async def test_pinecone_falls_back_to_bm25_when_retries_run_out():
    primary = FlakyStore(CHUNKS, failures=5)
    health = Health()
    store = FallbackStore(primary, LocalBM25Store(CHUNKS), health=health)

    result = await store.search("leave", ANALYST)

    assert result.degraded is True
    assert [hit.chunk.doc_id for hit in result.hits] == ["POL-001"]
    assert len(primary.searches) == fallback_bm25.PRIMARY_ATTEMPTS
    assert health.status("pinecone") == "down"


# --- the LLM fallback chain


def graph_chat(settings, models, user=ANALYST):
    agent = make_agent(settings, models, store=FakeStore(CHUNKS))
    client = TestClient(create_app(settings, agent=agent))
    return chat(client, settings, "How much leave?", user=user)


def test_a_persistent_sonnet_failure_falls_back_to_haiku(settings):
    def fast(messages):
        text = messages[0].text
        if "intent" in text:
            return '{"intent": "simple_qa", "plan": "Search."}'
        return "Haiku's answer: 25 days [POL-001#0]."

    models = resilient(
        scripted_models(fast=fast, smart=lambda m: ConnectionError("sonnet down")), settings
    )

    result = final(graph_chat(settings, models))

    assert result["answer"].startswith("Haiku's answer")
    assert result["degraded"] is True
    assert len(models.smart.inner.calls) == resilience.ATTEMPTS  # retried, then gave up


def test_both_models_failing_gives_the_canned_reply(settings):
    down = lambda messages: ConnectionError("down")  # noqa: E731
    models = resilient(scripted_models(fast=down, smart=down), settings)

    result = final(graph_chat(settings, models))

    assert result["answer"].startswith(NO_MODEL_INTRO)
    assert "[POL-001#0]" in result["answer"]
    assert result["degraded"] is True


# --- FAULT_* flags


def test_fault_llm_forces_the_canned_reply_without_calling_the_model(settings):
    faulty = settings.model_copy(update={"fault_llm": True})
    models = resilient(scripted_models(), faulty)

    result = final(graph_chat(faulty, models))

    assert result["answer"].startswith(NO_MODEL_INTRO)
    assert result["degraded"] is True
    assert models.smart.inner.calls == [] and models.fast.inner.calls == []


async def test_fault_llm_fails_a_plain_call_too(settings):
    faulty = settings.model_copy(update={"fault_llm": True})
    health = Health.from_settings(faulty)
    models = resilient(scripted_models(), faulty, health)

    with pytest.raises(InjectedFault, match="FAULT_LLM"):
        await models.fast.ainvoke("route this")
    assert models.fast.inner.calls == []
    assert health.status("llm:fast") == "fault_injected"


async def test_fault_pinecone_forces_the_bm25_fallback(settings, monkeypatch):
    from assistant.retrieval import hybrid

    primary = FakeStore(CHUNKS)
    monkeypatch.setattr(hybrid, "build_hybrid_search", lambda settings, chunks: primary)
    faulty = settings.model_copy(update={"fault_pinecone": True})
    health = Health.from_settings(faulty)

    store = fallback_bm25.build_vector_store(faulty, CHUNKS, health)
    result = await store.search("leave", ANALYST)

    assert result.degraded is True
    assert primary.searches == []
    assert health.status("pinecone") == "fault_injected"


async def test_without_the_flag_the_same_store_uses_pinecone(settings, monkeypatch):
    from assistant.retrieval import hybrid

    primary = FakeStore(CHUNKS)
    monkeypatch.setattr(hybrid, "build_hybrid_search", lambda settings, chunks: primary)
    configured = settings.model_copy(update={"pinecone_api_key": "pc-test"})
    health = Health.from_settings(configured)

    store = fallback_bm25.build_vector_store(configured, CHUNKS, health)
    result = await store.search("x", ANALYST)

    assert result.degraded is False
    assert len(primary.searches) == 1
    assert health.status("pinecone") == "ok"


async def test_fault_mcp_turns_every_call_into_an_error_result(settings):
    faulty = settings.model_copy(update={"fault_mcp": True})
    health = Health.from_settings(faulty)
    assert MCPClient.from_settings(faulty).fault is True

    client = MCPClient(lambda: Client(mcp), fault=True, health=health)
    tools = await client.tools()
    output = await client.call("employee_directory", {"query": "payments"})
    await client.close()

    assert len(tools) == 3  # still listed, so the agent can try and report the failure
    assert output.error == "MCP server unavailable"
    assert health.status("mcp") == "fault_injected"


# --- /health


def test_health_starts_from_the_config(settings):
    configured = settings.model_copy(
        update={"anthropic_api_key": "sk-test", "fault_mcp": True, "mcp_enabled": True}
    )

    body = TestClient(create_app(configured)).get("/health").json()

    assert body["status"] == "degraded"
    assert body["dependencies"]["llm"]["status"] == "unknown"
    assert body["dependencies"]["pinecone"]["status"] == "not_configured"
    assert body["dependencies"]["mcp"]["status"] == "fault_injected"


def test_health_shows_the_failing_dependency(settings):
    keys = {"anthropic_api_key": "sk-test", "pinecone_api_key": "pc-test"}
    app = create_app(settings.model_copy(update=keys))
    health = app.state.health
    down = lambda messages: ConnectionError("sonnet down")  # noqa: E731
    models = resilient(scripted_models(smart=down), settings, health)
    store = FallbackStore(FlakyStore(CHUNKS, failures=9), LocalBM25Store(CHUNKS), health=health)
    app.state.agent = make_agent(settings, models, store=store)
    client = TestClient(app)

    chat(client, settings, "How much leave?")
    body = client.get("/health").json()

    assert body["status"] == "degraded"
    llm = body["dependencies"]["llm"]
    assert llm["status"] == "down"
    assert llm["models"]["smart"]["status"] == "down"
    assert llm["models"]["smart"]["error"] == "ConnectionError: sonnet down"
    assert llm["models"]["fast"]["status"] == "ok"
    assert body["dependencies"]["pinecone"]["status"] == "down"


def test_health_shows_an_mcp_server_that_would_not_start(settings):
    import sys

    dead = settings.model_copy(update={"mcp_server_command": f"{sys.executable} -c pass"})
    app = create_app(dead)

    with TestClient(app) as client:
        body = client.get("/health").json()

    assert body["dependencies"]["mcp"]["status"] == "down"
    assert body["dependencies"]["mcp"]["error"].startswith("MCPError")


def test_health_is_ok_when_every_dependency_works():
    health = Health()
    for name in ("llm:smart", "llm:fast", "pinecone", "mcp"):
        health.ok(name)

    assert health.report()["status"] == "ok"


def test_pinned_statuses_survive_later_successes():
    health = Health()
    health.set("pinecone", "fault_injected")
    health.set("mcp", "not_configured")

    health.ok("pinecone")
    health.failed("mcp", ConnectionError("x"))

    assert health.status("pinecone") == "fault_injected"
    assert health.status("mcp") == "not_configured"


def test_a_recovered_dependency_reports_ok_again():
    health = Health()
    health.failed("pinecone", ConnectionError("blip"))
    assert health.report()["status"] == "degraded"

    health.ok("pinecone")

    assert health.report()["status"] == "ok"
    assert "error" not in health.report()["dependencies"]["pinecone"]

