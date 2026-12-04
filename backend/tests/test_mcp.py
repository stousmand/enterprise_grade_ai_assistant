"""BE-18: the MCP directory server, the MCP client, and MCP tools in the tool agent."""

import sys

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError

from assistant.agents.context import AgentContext
from assistant.agents.nodes.tools import tool_agent
from assistant.errors import ForbiddenError
from assistant.mcp_server.server import mcp
from assistant.tools.base import ToolContext
from assistant.tools.mcp_client import MCPClient, summary
from assistant.tools.registry import REGISTRY, available_tools, bind_tools, run_tool
from chat_helpers import ADMIN, ANALYST, VIEWER, call_node, scripted_models, state_for
from fake_llm import ScriptedChatModel, replies, tool_call

MCP_TOOLS = ["employee_directory", "incident_records", "service_catalog"]
BUILT_IN = ["knowledge_search", "python_analysis", "reindex_documents", "view_audit_log"]
ADMIN_TOOLS = ["reindex_documents", "view_audit_log"]


async def call_server(tool, **args):
    async with Client(mcp) as client:
        return (await client.call_tool(tool, args)).data


def in_memory() -> MCPClient:
    return MCPClient(lambda: Client(mcp))


def server_down() -> MCPClient:
    return MCPClient(lambda: Client(StdioTransport(command=sys.executable, args=["-c", "pass"])))


async def tools_with(client: MCPClient):
    return {**{spec.name: spec for spec in await client.tools()}, **REGISTRY}


# --- the server


async def test_employee_directory_finds_a_team():
    found = await call_server("employee_directory", query="payments platform team", limit=5)

    assert [e["name"] for e in found] == ["Dana Reyes", "Sam Okafor", "Lena Hart"]
    assert {e["team"] for e in found} == {"Payments Platform"}


async def test_employee_directory_finds_a_person_and_respects_the_limit():
    assert [e["title"] for e in await call_server("employee_directory", query="Okafor")] == [
        "Senior Site Reliability Engineer"
    ]
    assert len(await call_server("employee_directory", query="engineer", limit=2)) == 2
    assert await call_server("employee_directory", query="astronaut") == []


async def test_service_catalog_returns_the_owner_and_on_call():
    (service,) = await call_server("service_catalog", service="card-authorisation-gateway")

    assert service["owner_team"] == "Payments Platform"
    assert service["on_call"] == "Sam Okafor"
    assert service["tier"] == 1


async def test_service_catalog_filters_by_owner_team():
    found = await call_server("service_catalog", owner_team="core banking")

    assert [s["service"] for s in found] == ["batch-settlement", "core-ledger"]


async def test_incident_records_filters_and_sorts_newest_first():
    gateway = await call_server("incident_records", service="card-authorisation-gateway")
    assert [i["id"] for i in gateway] == ["INC-2125", "INC-2041"]

    sev1 = await call_server("incident_records", severity="sev1")
    assert [i["id"] for i in sev1] == ["INC-2118", "INC-2041"]

    recent = await call_server("incident_records", since="2025-11-01")
    assert [i["id"] for i in recent] == ["INC-2140", "INC-2125"]


async def test_the_server_holds_no_restricted_incident():
    every = await call_server("incident_records", limit=20)

    assert "INC-2131" not in {i["id"] for i in every}


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("employee_directory", {}),
        ("employee_directory", {"query": "x", "limit": 21}),
        ("incident_records", {"severity": "critical"}),
        ("incident_records", {"since": "last week"}),
    ],
)
async def test_the_server_rejects_invalid_arguments(tool, args):
    async with Client(mcp) as client:
        with pytest.raises(ToolError):
            await client.call_tool(tool, args)


# --- the client


async def test_the_client_lists_the_three_tools():
    client = in_memory()
    specs = await client.tools()
    await client.close()

    assert sorted(spec.name for spec in specs) == MCP_TOOLS
    schema = {spec.name: spec.schema() for spec in specs}["employee_directory"]
    assert schema["input_schema"]["required"] == ["query"]
    assert schema["description"].startswith("Find employees")


async def test_the_client_runs_the_server_over_stdio(settings):
    client = MCPClient.from_settings(settings)
    try:
        assert sorted(spec.name for spec in await client.tools()) == MCP_TOOLS
        output = await client.call("service_catalog", {"service": "card-authorisation-gateway"})
    finally:
        await client.close()

    assert output.error is None
    assert output.summary == "1 service found"


async def test_a_call_returns_records_and_a_summary():
    client = in_memory()
    output = await client.call("employee_directory", {"query": "payments platform team"})
    await client.close()

    assert output.summary == "3 employees found"
    assert len(output.data) == 3


async def test_a_tool_error_becomes_an_error_result():
    client = in_memory()
    output = await client.call("employee_directory", {"limit": 99})
    await client.close()

    assert output.data is None
    assert "validation error" in output.error


async def test_with_the_server_down_a_call_returns_an_error_result():
    client = server_down()

    assert await client.tools() == []
    output = await client.call("employee_directory", {"query": "x"})

    assert output.error == "MCP server unavailable"
    await client.close()


async def test_the_client_reconnects_after_a_failure():
    attempts = []

    def connect():
        attempts.append(1)
        if len(attempts) == 1:
            return Client(StdioTransport(command=sys.executable, args=["-c", "pass"]))
        return Client(mcp)

    client = MCPClient(connect)
    # The call fails on the dead session and is retried once on a fresh one.
    assert (await client.call("service_catalog", {})).summary == "8 services found"
    assert len(attempts) == 2
    await client.close()


@pytest.mark.parametrize(
    ("tool", "data", "expected"),
    [
        ("incident_records", [{}], "1 incident found"),
        ("incident_records", [], "0 incidents found"),
        ("other_tool", [{}, {}], "2 records found"),
        ("other_tool", {"ok": True}, "done"),
    ],
)
def test_summaries_count_the_records(tool, data, expected):
    assert summary(tool, data) == expected


# --- RBAC: analysts and admins only


async def test_a_viewer_never_has_the_mcp_tools_bound():
    tools = await tools_with(in_memory())
    model = ScriptedChatModel(reply=replies("ok"))

    bind_tools(model, VIEWER, tools)
    bind_tools(model, ANALYST, tools)
    bind_tools(model, ADMIN, tools)

    analyst = sorted(["knowledge_search", "python_analysis", *MCP_TOOLS])
    admin = sorted([*analyst, *ADMIN_TOOLS])
    assert model.bound == [["knowledge_search"], analyst, admin]
    assert [spec.name for spec in available_tools(VIEWER, tools)] == ["knowledge_search"]


async def test_a_viewer_calling_an_mcp_tool_directly_is_forbidden():
    tools = await tools_with(in_memory())

    with pytest.raises(ForbiddenError):
        await run_tool("employee_directory", {"query": "x"}, ToolContext(VIEWER), 5, tools)


# --- in the tool agent


async def agent_run(settings, monkeypatch, smart, client, user=ANALYST):
    context = AgentContext(
        settings=settings, models=scripted_models(smart=smart), tools=await tools_with(client)
    )
    state = state_for("Who is on payments?", user=user)
    run = await call_node(tool_agent, state, context, monkeypatch)
    await client.close()
    return run


def rows(run, status):
    return [a["detail"] for a in run.activities if a["status"] == status]


async def test_the_tool_agent_calls_an_mcp_tool(settings, monkeypatch):
    args = {"query": "payments platform team", "limit": 5}
    smart = replies(tool_call("employee_directory", **args), "Found them.")

    run = await agent_run(settings, monkeypatch, smart, in_memory())

    (done,) = rows(run, "done")
    assert done["tool"] == "employee_directory"
    assert done["args"] == args
    assert done["result"] == "3 employees found"
    assert run.update["tool_results"][0]["data"][0]["name"] == "Dana Reyes"


async def test_mcp_data_feeds_python_analysis(settings, monkeypatch):
    smart = replies(
        tool_call("incident_records", limit=20),
        tool_call("python_analysis", code="count_by(rows('incident_records'), 'severity')"),
        "Counted.",
    )

    run = await agent_run(settings, monkeypatch, smart, in_memory())

    assert run.update["tool_results"][1]["data"] == {"sev2": 3, "sev1": 2, "sev3": 2}


async def test_with_the_server_down_the_agent_reports_it_and_continues(settings, monkeypatch):
    client = in_memory()
    smart = replies(tool_call("service_catalog", service="core-ledger"), "Carrying on.")
    tools = await tools_with(client)
    await client.close()
    client._connect = lambda: Client(
        StdioTransport(command=sys.executable, args=["-c", "pass"])
    )
    context = AgentContext(settings=settings, models=scripted_models(smart=smart), tools=tools)

    run = await call_node(tool_agent, state_for("Who owns the ledger?"), context, monkeypatch)

    (failed,) = rows(run, "failed")
    assert failed["error"] == "MCP server unavailable"
    assert run.update["degraded"] is True
    assert run.update["errors"][0]["message"] == "MCP server unavailable"
    assert "MCP server unavailable" in context.models.smart.calls[1][-1].text


# --- the app's lifespan


def test_the_app_loads_the_mcp_tools_at_startup(settings):
    from fastapi.testclient import TestClient

    from assistant.api.main import create_app

    app = create_app(settings)
    with TestClient(app):
        tools = app.state.agent.context.tools
        assert sorted(tools) == sorted([*BUILT_IN, *MCP_TOOLS])


def test_the_app_starts_without_mcp_when_it_is_disabled(settings):
    from fastapi.testclient import TestClient

    from assistant.api.main import create_app

    app = create_app(settings.model_copy(update={"mcp_enabled": False}))
    with TestClient(app):
        assert sorted(app.state.agent.context.tools) == BUILT_IN


async def test_a_server_that_never_answers_times_out_at_startup(monkeypatch):
    from assistant.tools import mcp_client

    monkeypatch.setattr(mcp_client, "START_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(mcp_client, "CLOSE_TIMEOUT_SECONDS", 0.5)
    hang = "import time; time.sleep(30)"
    client = MCPClient(lambda: Client(StdioTransport(command=sys.executable, args=["-c", hang])))

    assert await client.tools() == []
    await client.close()
