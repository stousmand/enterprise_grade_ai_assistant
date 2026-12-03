"""BE-19: admin tools, the HITL interrupt and `POST /chat/resume`."""

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from assistant.agents.context import AgentContext
from assistant.agents.nodes.hitl import approved
from assistant.agents.nodes.response import CANCELLED, response_agent
from assistant.api.main import create_app
from assistant.retrieval.fallback_bm25 import FallbackStore, LocalBM25Store
from assistant.security.audit import AuditLog
from assistant.tools import admin_tools
from assistant.tools.admin_tools import AuditLogArgs, ReindexArgs, parse_since
from chat_helpers import (
    ADMIN,
    ANALYST,
    VIEWER,
    activity_nodes,
    bearer,
    call_node,
    chat,
    final,
    make_agent,
    make_chunk,
    names,
    parse_sse,
    scripted_models,
    state_for,
)
from fake_llm import tool_call

ROUTE_TOOL = '{"intent": "tool_task", "plan": "Use the admin tool."}'
REINDEX_ARGS = {"namespaces": ["public"], "reason": "requested in chat"}


def smart_calling(tool, answer="The admin action is complete.", **args):
    """The tool agent calls `tool` once; the response agent then answers `answer`."""

    def reply(messages):
        if "tool agent" in messages[0].text:
            if any(m.type == "tool" for m in messages):
                return "Requested."
            return tool_call(tool, **args)
        return answer

    return reply


@pytest.fixture
def ingests(monkeypatch):
    """Counts the reindex tool's corpus reads: the tool has run once per entry."""
    calls = []
    real = admin_tools.ingest

    def counted(docs_dir):
        calls.append(docs_dir)
        return real(docs_dir)

    monkeypatch.setattr(admin_tools, "ingest", counted)
    return calls


def store():
    chunks = [make_chunk("POL-001"), make_chunk("CON-001", access_level="confidential")]
    return FallbackStore(None, LocalBM25Store(chunks))


def admin_client(settings, smart, user_store=None):
    models = scripted_models(fast=ROUTE_TOOL, smart=smart)
    agent = make_agent(settings, models, store=user_store or store())
    return TestClient(create_app(settings, agent=agent)), agent


def resume(client, settings, thread_id="t1", approved=True, user=ADMIN):
    return client.post(
        "/chat/resume",
        json={"thread_id": thread_id, "approved": approved},
        headers=bearer(settings, user),
    )


# --- the interrupt


def test_an_admin_asking_to_reindex_gets_an_interrupt_and_nothing_runs(settings, ingests):
    client, _ = admin_client(settings, smart_calling("reindex_documents", **REINDEX_ARGS))

    events = chat(client, settings, "Reindex the public documents", user=ADMIN)

    assert names(events)[-1] == "interrupt"
    assert events[-1].data == {
        "action": "reindex_documents",
        "args": REINDEX_ARGS,
        "thread_id": "t1",
    }
    assert "final" not in names(events)
    assert ingests == []
    tool_done = [
        e.data["detail"] for e in events
        if e.event == "activity" and e.data["node"] == "tool_agent" and e.data["status"] == "done"
    ]
    assert tool_done == [
        {"tool": "reindex_documents", "args": REINDEX_ARGS, "needs_approval": True,
         "result": "waiting for approval"}
    ]
    assert activity_nodes(events, "running")[-1] == "hitl"


def test_approving_runs_the_tool_once_and_ends_with_final(settings, ingests):
    client, agent = admin_client(settings, smart_calling("reindex_documents", **REINDEX_ARGS))
    chat(client, settings, "Reindex the public documents", user=ADMIN)

    response = resume(client, settings, approved=True)

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert names(events)[-1] == "final"
    assert len(ingests) == 1
    hitl_done = [e.data["detail"] for e in events if e.event == "activity"
                 and e.data["node"] == "hitl" and e.data["status"] == "done"]
    assert hitl_done == [{"action": "reindex_documents", "decision": "approved"}]
    tool_done = [e.data["detail"] for e in events if e.event == "activity"
                 and e.data["node"] == "tool_agent" and e.data["status"] == "done"]
    assert tool_done[0]["result"].startswith("Reindexing finished: ")
    assert final(events)["answer"].startswith("The admin action is complete.")

    # The thread is no longer waiting: a second resume can't run it again.
    again = resume(client, settings, approved=True)
    assert again.status_code == 409
    assert again.json()["code"] == "nothing_to_resume"
    assert len(ingests) == 1

    events = [e["event"] for e in agent.context.audit.entries(datetime(2000, 1, 1, tzinfo=UTC), 10)]
    assert events == ["tool_call", "action_approved", "approval_requested"]


def test_rejecting_never_runs_the_tool(settings, ingests):
    client, agent = admin_client(settings, smart_calling("reindex_documents", **REINDEX_ARGS))
    chat(client, settings, "Reindex the public documents", user=ADMIN)

    events = parse_sse(resume(client, settings, approved=False).text)

    assert names(events)[-1] == "final"
    assert final(events)["answer"] == CANCELLED.format(action="reindex_documents")
    assert ingests == []
    assert "tool_agent" not in activity_nodes(events, "running")
    entries = agent.context.audit.entries(datetime(2000, 1, 1, tzinfo=UTC), 10)
    assert [e["event"] for e in entries] == ["action_rejected", "approval_requested"]


def test_resuming_with_no_pending_interrupt_is_an_error(settings):
    client, _ = admin_client(settings, smart_calling("reindex_documents", **REINDEX_ARGS))

    response = resume(client, settings, thread_id="never-used")

    assert response.status_code == 409
    assert response.json() == {
        "code": "nothing_to_resume",
        "message": "There's no action waiting for approval in this conversation.",
    }


def test_resuming_a_finished_thread_is_an_error(settings):
    client, _ = admin_client(settings, "A plain answer.")
    chat(client, settings, "What is the leave policy?", user=ADMIN)

    assert resume(client, settings).status_code == 409


def test_another_user_cannot_resume_an_admins_thread(settings, ingests):
    client, _ = admin_client(settings, smart_calling("reindex_documents", **REINDEX_ARGS))
    chat(client, settings, "Reindex the public documents", user=ADMIN)

    other = resume(client, settings, approved=True, user=ANALYST)

    assert other.status_code == 409
    assert ingests == []


@pytest.mark.parametrize(
    "body",
    [{"thread_id": "t1"}, {"thread_id": "t1", "approved": "yes"}, {"approved": True}],
)
def test_resume_needs_a_thread_and_a_boolean_decision(settings, body):
    client, _ = admin_client(settings, "x")

    response = client.post("/chat/resume", json=body, headers=bearer(settings, ADMIN))

    assert response.status_code == 422


def test_resume_needs_a_signed_in_user(settings):
    client, _ = admin_client(settings, "x")

    response = client.post("/chat/resume", json={"thread_id": "t1", "approved": True})

    assert response.status_code == 401


@pytest.mark.parametrize("user", [ANALYST, VIEWER])
def test_a_non_admin_asking_to_reindex_is_forbidden_before_any_interrupt(settings, ingests, user):
    client, _ = admin_client(settings, smart_calling("reindex_documents", **REINDEX_ARGS))

    events = chat(client, settings, "Reindex the documents", user=user)

    assert names(events)[-1] == "error"
    assert events[-1].data["code"] == "forbidden"
    assert "interrupt" not in names(events)
    assert "hitl" not in activity_nodes(events)
    assert ingests == []


def test_invalid_admin_arguments_never_reach_approval(settings, ingests):
    smart = smart_calling("reindex_documents", namespaces=["secret"], reason="x")
    client, _ = admin_client(settings, smart)

    events = chat(client, settings, "Reindex the secret documents", user=ADMIN)

    assert "interrupt" not in names(events)
    assert names(events)[-1] == "final"
    failed = [e.data["detail"] for e in events if e.event == "activity"
              and e.data["status"] == "failed"]
    assert failed[0]["error"] == "invalid arguments (namespaces.0)"


def test_the_audit_log_tool_reads_the_log_after_approval(settings):
    smart = smart_calling("view_audit_log", since="last 7 days", limit=50)
    client, _ = admin_client(settings, smart)
    events = chat(client, settings, "Show me the audit log", user=ADMIN)
    assert events[-1].data["action"] == "view_audit_log"

    events = parse_sse(resume(client, settings).text)

    tool_done = [e.data["detail"] for e in events if e.event == "activity"
                 and e.data["node"] == "tool_agent" and e.data["status"] == "done"]
    # It sees the approval it was requested and granted with.
    assert tool_done[0]["result"] == "2 events since last 7 days"


# --- the pieces


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        ({"approved": True}, True),
        (True, True),
        ({"approved": False}, False),
        ({"approved": "true"}, False),
        ({}, False),
        ("yes", False),
        (None, False),
    ],
)
def test_only_an_explicit_true_approves(decision, expected):
    assert approved(decision) is expected


async def test_reindex_rebuilds_only_the_requested_namespaces(settings):
    fallback = store()
    context = admin_tools.ToolContext(user=ADMIN, store=fallback, settings=settings)

    output = await admin_tools.reindex_documents(context, ReindexArgs(namespaces=["public"]))

    by_namespace = output.data["namespaces"]
    assert set(by_namespace) == {"public"} and by_namespace["public"] > 1
    assert output.summary.startswith(f"Reindexing finished: {by_namespace['public']:,} chunks")
    ids = {chunk.id for chunk in fallback.fallback.chunks}
    assert "CON-001#0" in ids  # confidential was left as it was
    assert "POL-001#0" not in ids  # the fake public chunk was replaced by the corpus


async def test_reindex_needs_a_rebuildable_store(settings):
    context = admin_tools.ToolContext(user=ADMIN, store=None, settings=settings)

    with pytest.raises(RuntimeError, match="can't be reindexed"):
        await admin_tools.reindex_documents(context, ReindexArgs())


@pytest.mark.parametrize(
    "args",
    [{"namespaces": []}, {"namespaces": ["secret"]}, {"reason": ""}, {"force": True}],
)
def test_reindex_arguments_are_validated(args):
    with pytest.raises(ValidationError):
        ReindexArgs.model_validate(args)


def test_parse_since():
    now = datetime(2026, 12, 3, 12, tzinfo=UTC)

    assert parse_since("last 7 days", now) == datetime(2026, 11, 26, 12, tzinfo=UTC)
    assert parse_since("Last 24  hours", now) == datetime(2026, 12, 2, 12, tzinfo=UTC)
    assert parse_since("last 1 week", now) == datetime(2026, 11, 26, 12, tzinfo=UTC)
    assert parse_since("2026-12-01", now) == datetime(2026, 12, 1, tzinfo=UTC)


@pytest.mark.parametrize("since", ["yesterday", "last 7 fortnights", "last -1 days", ""])
def test_audit_log_arguments_are_validated(since):
    with pytest.raises(ValidationError):
        AuditLogArgs(since=since)


def test_the_audit_log_is_newest_first_and_bounded():
    log = AuditLog(max_entries=3)
    for i in range(5):
        log.record("tool_call", ADMIN, n=i)

    entries = log.entries(datetime(2000, 1, 1, tzinfo=UTC), limit=10)
    assert [e["n"] for e in entries] == [4, 3, 2]
    assert entries[0]["user"] == "admin" and entries[0]["role"] == "admin"
    assert log.entries(datetime(2100, 1, 1, tzinfo=UTC), limit=10) == []


async def test_without_a_model_an_approved_action_reports_its_result(settings, monkeypatch):
    pending = {"tool": "reindex_documents", "args": {}, "status": "done", "result": "Done it."}
    state = state_for(
        "Reindex", user=ADMIN, pending_action=pending,
        tool_results=[{"tool": "reindex_documents", "args": {}, "result": "Done it."}],
    )

    run = await call_node(response_agent, state, AgentContext(settings=settings), monkeypatch)

    assert run.update["answer"] == "Approved and done. Done it."


# --- without a model


def test_without_a_model_an_admin_can_still_reindex_by_keyword(settings, ingests):
    agent = make_agent(settings, None, store=store())
    client = TestClient(create_app(settings, agent=agent))

    events = chat(client, settings, "Please reindex the documents", user=ADMIN)

    assert events[-1].data == {
        "action": "reindex_documents",
        "args": {
            "namespaces": ["public", "internal", "confidential", "restricted"],
            "reason": "requested in chat",
        },
        "thread_id": "t1",
    }
    events = parse_sse(resume(client, settings).text)
    assert len(ingests) == 1
    assert final(events)["answer"].startswith("Approved and done. Reindexing finished: ")


def test_without_a_model_an_analyst_asking_to_reindex_is_forbidden(settings, ingests):
    agent = make_agent(settings, None, store=store())
    client = TestClient(create_app(settings, agent=agent))

    events = chat(client, settings, "Reindex everything", user=ANALYST)

    assert events[-1].data["code"] == "forbidden"
    assert ingests == []


def test_without_a_model_the_audit_log_needs_approval_too(settings):
    agent = make_agent(settings, None, store=store())
    client = TestClient(create_app(settings, agent=agent))

    events = chat(client, settings, "Show the audit log", user=ADMIN)

    assert events[-1].data["action"] == "view_audit_log"
    assert events[-1].data["args"] == {"since": "last 7 days", "limit": 50}
