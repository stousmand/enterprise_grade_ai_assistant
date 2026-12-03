"""BE-17: the tool registry, knowledge_search, python_analysis and the tool agent."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from assistant.agents.context import AgentContext
from assistant.agents.nodes.tools import MAX_CALLS, NO_MODEL_NOTE, tool_agent
from assistant.api.main import create_app
from assistant.errors import ForbiddenError, ToolTimeout
from assistant.security.rbac import ROLE_TOOLS
from assistant.security.sandbox import SandboxViolation
from assistant.tools import registry
from assistant.tools.base import ToolContext, ToolOutput, ToolSpec
from assistant.tools.knowledge_search import KnowledgeSearchArgs
from assistant.tools.python_analysis import PythonAnalysisArgs
from assistant.tools.registry import (
    REGISTRY,
    ToolUnavailable,
    available_tools,
    bind_tools,
    run_tool,
)
from chat_helpers import (
    ADMIN,
    ANALYST,
    VIEWER,
    FakeStore,
    activity_nodes,
    call_node,
    chat,
    final,
    make_agent,
    make_chunk,
    names,
    scripted_models,
    state_for,
)
from fake_llm import ScriptedChatModel, replies, tool_call, tool_calls

ROUTE_TOOL = '{"intent": "tool_task", "plan": "Use the tools."}'
TIMEOUT = 5.0


def tool_rows(run, status=None):
    return [
        a["detail"]
        for a in run.activities
        if a["node"] == "tool_agent" and (status is None or a["status"] == status)
    ]


# --- which tools each role gets (spec §4)


def test_role_tools_match_the_spec_table():
    assert ROLE_TOOLS["viewer"] == {"knowledge_search"}
    assert ROLE_TOOLS["analyst"] == {
        "knowledge_search",
        "python_analysis",
        "employee_directory",
        "service_catalog",
        "incident_records",
    }
    assert ROLE_TOOLS["admin"] == ROLE_TOOLS["analyst"] | {"reindex_documents", "view_audit_log"}


@pytest.mark.parametrize(
    ("user", "expected"),
    [
        (VIEWER, ["knowledge_search"]),
        (ANALYST, ["knowledge_search", "python_analysis"]),
        (
            ADMIN,
            ["knowledge_search", "python_analysis", "reindex_documents", "view_audit_log"],
        ),
    ],
)
def test_the_registry_binds_only_the_roles_tools(user, expected):
    model = ScriptedChatModel(reply=replies("ok"))

    assert [spec.name for spec in available_tools(user)] == expected
    bind_tools(model, user)
    assert model.bound == [expected]


def test_every_registered_tool_is_in_the_rbac_table():
    assert set(REGISTRY) <= ROLE_TOOLS["admin"]


def test_tool_schemas_are_in_anthropic_format():
    schema = REGISTRY["knowledge_search"].schema()

    assert schema["name"] == "knowledge_search"
    assert schema["description"]
    assert set(schema["input_schema"]["properties"]) == {"query", "filters", "k"}
    assert schema["input_schema"]["required"] == ["query"]


# --- run_tool: RBAC re-check, validation, timeout


async def test_a_tool_the_role_lacks_is_forbidden_even_when_called_directly():
    context = ToolContext(user=VIEWER, datasets={"x": [{"a": 1}]})

    with pytest.raises(ForbiddenError) as raised:
        await run_tool("python_analysis", {"code": "1"}, context, TIMEOUT)
    assert raised.value.code == "forbidden"


async def test_an_unknown_tool_is_forbidden():
    with pytest.raises(ForbiddenError):
        await run_tool("delete_everything", {}, ToolContext(user=ADMIN), TIMEOUT)


async def test_rbac_is_checked_before_the_arguments():
    with pytest.raises(ForbiddenError):
        await run_tool("python_analysis", {"bogus": True}, ToolContext(user=VIEWER), TIMEOUT)


async def test_an_allowed_but_unregistered_tool_is_unavailable():
    with pytest.raises(ToolUnavailable):
        await run_tool("employee_directory", {}, ToolContext(user=ANALYST), TIMEOUT)


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"query": ""},
        {"query": "x" * 501},
        {"query": "fraud", "k": 0},
        {"query": "fraud", "k": 11},
        {"query": "fraud", "k": "many"},
        {"query": "fraud", "top_k": 3},
        {"query": "fraud", "filters": {"document_type": "spreadsheet"}},
        {"query": "fraud", "filters": {"access_level": "restricted"}},
    ],
)
async def test_invalid_knowledge_search_arguments_fail_validation(args):
    store = FakeStore([make_chunk("POL-001")])

    with pytest.raises(ValidationError):
        await run_tool("knowledge_search", args, ToolContext(user=ADMIN, store=store), TIMEOUT)
    assert store.searches == []


@pytest.mark.parametrize("args", [{}, {"code": ""}, {"code": "1", "data": []}])
def test_invalid_python_analysis_arguments_fail_validation(args):
    with pytest.raises(ValidationError):
        PythonAnalysisArgs.model_validate(args)


async def slow(context, args):
    await asyncio.sleep(5)
    return ToolOutput(summary="too late")


def slow_spec(name="knowledge_search"):
    return ToolSpec(name=name, description="Slow.", args=KnowledgeSearchArgs, run=slow)


async def test_a_slow_tool_raises_tool_timeout():
    tools = {"knowledge_search": slow_spec()}

    with pytest.raises(ToolTimeout) as raised:
        await run_tool(
            "knowledge_search", {"query": "x"}, ToolContext(user=VIEWER), 0.05, registry=tools
        )
    assert raised.value.code == "tool_timeout"
    assert "0.05s" in raised.value.message


# --- knowledge_search


async def test_knowledge_search_passes_query_filters_and_k_to_the_store():
    store = FakeStore([make_chunk("POL-001"), make_chunk("POL-002")])
    args = {"query": "card fraud", "filters": {"department": "Risk"}, "k": 2}

    output = await run_tool("knowledge_search", args, ToolContext(user=ANALYST, store=store), 5)

    assert store.searches == [
        {"query": "card fraud", "user": ANALYST, "top_k": 2, "filters": {"department": "Risk"}}
    ]
    assert output.summary == "2 passages found"
    assert [item["id"] for item in output.evidence] == ["POL-001#0", "POL-002#0"]
    assert output.data[0] == {
        "id": "POL-001#0",
        "title": "Title of POL-001",
        "department": "Operations",
        "document_type": "policy",
        "created_date": "2026-03-01",
    }


async def test_knowledge_search_drops_chunks_outside_the_users_namespaces():
    store = FakeStore([make_chunk("RST-001", access_level="restricted"), make_chunk("POL-001")])

    output = await run_tool("knowledge_search", {"query": "x"}, ToolContext(VIEWER, store), 5)

    assert [item["id"] for item in output.evidence] == ["POL-001#0"]
    assert output.summary == "1 passage found"


async def test_knowledge_search_says_when_the_fallback_answered():
    store = FakeStore([make_chunk("POL-001")], degraded=True)

    output = await run_tool("knowledge_search", {"query": "x"}, ToolContext(VIEWER, store), 5)

    assert output.summary == "1 passage found (keyword fallback)"


# --- python_analysis

PEOPLE = [
    {"name": "Dana", "team": "payments", "tenure": 6},
    {"name": "Sam", "team": "payments", "tenure": 2},
    {"name": "Lena", "team": "cards", "tenure": 4},
]


async def analyse(code, datasets=None):
    datasets = {"people": PEOPLE} if datasets is None else datasets
    context = ToolContext(user=ANALYST, datasets=datasets)
    return await run_tool("python_analysis", {"code": code}, context, TIMEOUT)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("count_by(rows('people'), 'team')", {"payments": 2, "cards": 1}),
        ("group_mean(rows('people'), 'team', 'tenure')", {"cards": 4.0, "payments": 4.0}),
        (
            "describe(rows('people'), 'tenure')",
            {"count": 3, "mean": 4.0, "min": 2, "max": 6},
        ),
        ("[p['name'] for p in top(rows('people'), 'tenure', 2)]", ["Dana", "Lena"]),
        ("result = len(where(rows('people'), team='payments'))", 2),
        ("columns(rows('people'))", ["name", "team", "tenure"]),
    ],
)
async def test_python_analysis_runs_pandas_helpers(code, expected):
    output = await analyse(code)

    assert output.data == expected
    json.dumps(output.data)  # plain JSON, no numpy types


async def test_python_analysis_summarises_its_result():
    assert (await analyse("rows('people')")).summary == "3 rows"
    assert (await analyse("count_by(rows('people'), 'team')")).summary == "2 values"
    assert (await analyse("1 + 1")).summary == "2"


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "rows('people').__class__",
        "open('/etc/passwd')",
        "eval('1')",
    ],
)
async def test_python_analysis_runs_in_the_sandbox(code):
    with pytest.raises(SandboxViolation):
        await analyse(code)


async def test_python_analysis_cannot_reach_pandas_methods():
    # Helpers return plain rows, and pandas' own methods aren't allow-listed.
    with pytest.raises(SandboxViolation, match="to_csv"):
        await analyse("top(rows('people'), 'tenure').to_csv('/tmp/x')")


async def test_python_analysis_names_the_missing_dataset():
    with pytest.raises(Exception, match="no dataset 'incidents'; available: people"):
        await analyse("rows('incidents')")


# --- the tool_agent node


def tool_context(settings, smart, store=None, **overrides):
    models = scripted_models(smart=smart)
    settings = settings.model_copy(update=overrides) if overrides else settings
    return AgentContext(settings=settings, models=models, store=store), models.smart


async def test_the_tool_agent_reports_each_call(settings, monkeypatch):
    store = FakeStore([make_chunk("POL-001")])
    context, smart = tool_context(
        settings, replies(tool_call("knowledge_search", query="card fraud"), "Found it."), store
    )

    run = await call_node(tool_agent, state_for("Find the fraud policy"), context, monkeypatch)

    running, done = tool_rows(run)
    assert running == {"tool": "knowledge_search", "args": {"query": "card fraud"}}
    assert done["tool"] == "knowledge_search"
    assert done["args"] == {"query": "card fraud"}
    assert done["result"] == "1 passage found"
    assert isinstance(done["duration_ms"], int)
    assert smart.bound == [["knowledge_search", "python_analysis"]]
    assert run.update["tool_results"][0]["result"] == "1 passage found"
    assert [item["id"] for item in run.update["evidence"]] == ["POL-001#0"]
    assert "errors" not in run.update
    # The model saw the tool's result before its second turn.
    assert "1 passage found" in smart.calls[1][-1].text


async def test_the_tool_agent_chains_search_into_analysis(settings, monkeypatch):
    store = FakeStore([make_chunk("POL-001"), make_chunk("RUN-001", document_type="runbook")])
    smart = replies(
        tool_call("knowledge_search", query="controls"),
        tool_call("python_analysis", code="count_by(rows('knowledge_search'), 'document_type')"),
        "Counted.",
    )
    context, _ = tool_context(settings, smart, store)

    run = await call_node(tool_agent, state_for("How many of each?"), context, monkeypatch)

    analysis = run.update["tool_results"][1]
    assert analysis["tool"] == "python_analysis"
    assert analysis["data"] == {"policy": 1, "runbook": 1}


async def test_a_slow_tool_times_out_and_the_agent_continues(settings, monkeypatch):
    monkeypatch.setitem(registry.REGISTRY, "knowledge_search", slow_spec())
    smart = replies(tool_call("knowledge_search", query="x"), "Carrying on without it.")
    context, model = tool_context(settings, smart, tool_timeout_seconds=0.05)

    run = await call_node(tool_agent, state_for("Search"), context, monkeypatch)

    (failed,) = tool_rows(run, "failed")
    assert failed["error"] == "knowledge_search took longer than 0.05s"
    assert "duration_ms" in failed
    assert run.update["tool_results"] == [
        {"tool": "knowledge_search", "args": {"query": "x"}, "error": failed["error"]}
    ]
    assert run.update["degraded"] is True
    assert run.update["errors"][0]["error"] == "ToolTimeout"
    assert len(model.calls) == 2
    assert "took longer" in model.calls[1][-1].text


async def test_invalid_arguments_from_the_model_are_reported_back(settings, monkeypatch):
    smart = replies(tool_call("knowledge_search", query="x", k=50), "Fine.")
    context, model = tool_context(settings, smart, FakeStore([]))

    run = await call_node(tool_agent, state_for("Search"), context, monkeypatch)

    (failed,) = tool_rows(run, "failed")
    assert failed["error"] == "invalid arguments (k)"
    assert "errors" not in run.update
    assert "invalid arguments (k)" in model.calls[1][-1].text


async def test_a_rejected_analysis_plan_is_reported_back(settings, monkeypatch):
    smart = replies(tool_call("python_analysis", code="import os"), "Fine.")
    context, model = tool_context(settings, smart)

    run = await call_node(tool_agent, state_for("Analyse"), context, monkeypatch)

    (failed,) = tool_rows(run, "failed")
    assert failed["error"] == "forbidden import (line 1)"
    assert "forbidden import" in model.calls[1][-1].text


async def test_a_forbidden_call_ends_the_turn(settings, monkeypatch):
    context, _ = tool_context(settings, replies(tool_call("python_analysis", code="1")))

    with pytest.raises(ForbiddenError):
        await call_node(tool_agent, state_for("Analyse", user=VIEWER), context, monkeypatch)


async def test_the_tool_agent_stops_after_max_calls(settings, monkeypatch):
    calls = [("knowledge_search", {"query": f"q{i}"}) for i in range(MAX_CALLS + 2)]
    context, model = tool_context(settings, replies(tool_calls(*calls)), FakeStore([]))

    run = await call_node(tool_agent, state_for("Search a lot"), context, monkeypatch)

    assert len(run.update["tool_results"]) == MAX_CALLS
    assert len(model.calls) == 1  # no further round once the budget is spent


async def test_without_tool_calls_the_agent_says_none_were_needed(settings, monkeypatch):
    context, _ = tool_context(settings, replies("Nothing to look up."))

    run = await call_node(tool_agent, state_for("Hello"), context, monkeypatch)

    assert tool_rows(run, "done") == [{"tool": "none", "result": "no tool was needed"}]
    assert run.update["tool_results"] == []


async def test_without_a_model_the_agent_searches_the_documents(settings, monkeypatch):
    store = FakeStore([make_chunk("POL-001")])
    context = AgentContext(settings=settings, models=None, store=store)

    run = await call_node(tool_agent, state_for("Fraud policy"), context, monkeypatch)

    assert store.searches[0]["query"] == "Fraud policy"
    assert run.update["degraded"] is True
    assert run.update["notes"] == [NO_MODEL_NOTE]
    assert [item["id"] for item in run.update["evidence"]] == ["POL-001#0"]


# --- through the graph and the API


def smart_for_tools(answer):
    """Smart model: one search from the tool agent, then the response agent's answer."""

    def reply(messages):
        if any("tool agent" in m.text for m in messages[:1]):
            done = any(m.type == "tool" for m in messages)
            return "Gathered." if done else tool_call("knowledge_search", query="fraud")
        return answer

    return reply


def test_a_tool_task_streams_tool_rows_and_a_cited_answer(settings):
    store = FakeStore([make_chunk("POL-001")])
    models = scripted_models(fast=ROUTE_TOOL, smart=smart_for_tools("Use MFA [POL-001#0]."))
    agent = make_agent(settings, models, store=store)

    events = chat(TestClient(create_app(settings, agent=agent)), settings, "Fraud policy?")

    assert activity_nodes(events, "done")[:3] == ["input_guard", "supervisor", "tool_agent"]
    result = final(events)
    assert result["answer"].startswith("Use MFA")
    assert [c["doc_id"] for c in result["citations"]] == ["POL-001"]


def test_a_forbidden_tool_ends_the_stream_with_a_forbidden_error(settings):
    def smart(messages):
        return tool_call("python_analysis", code="1")

    agent = make_agent(settings, scripted_models(fast=ROUTE_TOOL, smart=smart))
    client = TestClient(create_app(settings, agent=agent))

    events = chat(client, settings, "Analyse the incidents", user=VIEWER)

    assert names(events)[-1] == "error"
    assert events[-1].data["code"] == "forbidden"
    assert events[-1].data["message"] == "You don't have access to this action."
    failed = [e.data for e in events if e.event == "activity" and e.data["status"] == "failed"]
    assert failed[-1]["detail"] == {
        "tool": "python_analysis",
        "args": {"code": "1"},
        "error": "forbidden",
    }
    assert "final" not in names(events)
