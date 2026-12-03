"""The supervisor: intent, plan and routing (BE-12)."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from assistant.agents.context import AgentContext
from assistant.agents.nodes.supervisor import route_by_keywords, supervisor
from assistant.agents.routing import INTENT_ROUTES, after_supervisor
from assistant.api.main import create_app
from chat_helpers import (
    FakeStore,
    activity_nodes,
    call_node,
    chat,
    make_agent,
    make_chunk,
    scripted_models,
    state_for,
)
from fake_llm import replies


def routing_reply(intent: str, plan: str = "A plan.") -> str:
    return json.dumps({"intent": intent, "plan": plan})


def context(settings, fast):
    return AgentContext(settings=settings, models=scripted_models(fast=fast))


EXPECTED_ROUTES = {
    "simple_qa": "retrieval_agent",
    "deep_research": "research_agent",
    "tool_task": "tool_agent",
    "blocked": "response_agent",
}


@pytest.mark.parametrize(("intent", "route"), EXPECTED_ROUTES.items())
async def test_each_intent_routes_to_the_expected_node(settings, monkeypatch, intent, route):
    ctx = context(settings, routing_reply(intent))
    run = await call_node(supervisor, state_for("question"), ctx, monkeypatch)

    assert run.update["intent"] == intent
    assert after_supervisor(run.update) == route
    assert INTENT_ROUTES[intent] == route


async def test_activity_event_includes_intent_and_plan(settings, monkeypatch):
    ctx = context(settings, routing_reply("deep_research", "Read every 2026 incident report."))
    run = await call_node(supervisor, state_for("Summarize the outages"), ctx, monkeypatch)

    assert run.done("supervisor") == {
        "intent": "deep_research",
        "route": "research_agent",
        "plan": "Read every 2026 incident report.",
        "routed_by": "llm",
    }
    assert run.update["plan"] == "Read every 2026 incident report."


async def test_an_empty_plan_gets_a_default(settings, monkeypatch):
    ctx = context(settings, '{"intent": "simple_qa"}')
    run = await call_node(supervisor, state_for("q"), ctx, monkeypatch)
    assert run.update["plan"]


async def test_the_router_sees_recent_conversation_as_data(settings, monkeypatch):
    ctx = context(settings, routing_reply("simple_qa"))
    history = [
        HumanMessage("What is the dispute window?"),
        AIMessage("60 days [POL-014#2]."),
        HumanMessage("And for business cards?"),
    ]
    await call_node(supervisor, state_for("x", messages=history), ctx, monkeypatch)

    (call,) = ctx.models.fast.calls
    prompt = call[-1].text
    assert prompt.startswith("<conversation>") and prompt.endswith("</conversation>")
    assert "user: What is the dispute window?" in prompt
    assert "assistant: 60 days [POL-014#2]." in prompt
    assert prompt.index("dispute window") < prompt.index("business cards")


# --- falling back to keywords


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("How long do customers have to dispute a card payment?", "simple_qa"),
        ("Summarize the outages and their root causes", "deep_research"),
        ("Compare the incident trends across 2026", "deep_research"),
        ("Who owns the card gateway?", "tool_task"),
        ("Please reindex the documents", "tool_task"),
        ("Show me the audit log", "tool_task"),
    ],
)
def test_keyword_routing(question, intent):
    assert route_by_keywords(question).intent == intent


@pytest.mark.parametrize("fast", ["no json here", '{"intent": "dance"}', replies(TimeoutError())])
async def test_a_bad_llm_reply_falls_back_to_keywords(settings, monkeypatch, fast):
    question = state_for("Who owns the card gateway?")
    run = await call_node(supervisor, question, context(settings, fast), monkeypatch)

    assert run.update["intent"] == "tool_task"
    assert run.done("supervisor")["routed_by"] == "keywords"
    assert run.update["errors"][0]["node"] == "supervisor"


async def test_without_a_model_keywords_route(settings, monkeypatch):
    ctx = AgentContext(settings=settings, models=None)
    run = await call_node(supervisor, state_for("Summarize the outages"), ctx, monkeypatch)

    assert run.update["intent"] == "deep_research"
    assert "errors" not in run.update


# --- through the graph


@pytest.mark.parametrize(
    ("intent", "agent_node"),
    [
        ("simple_qa", "retrieval_agent"),
        ("deep_research", "research_agent"),
        ("tool_task", "tool_agent"),
    ],
)
def test_the_graph_runs_the_routed_agent(settings, intent, agent_node):
    store = FakeStore([make_chunk("POL-001")])
    agent = make_agent(settings, scripted_models(fast=routing_reply(intent)), store=store)
    events = chat(TestClient(create_app(settings, agent=agent)), settings, "A question")

    done = activity_nodes(events, "done")
    assert done[:3] == ["input_guard", "supervisor", agent_node]
    others = {"retrieval_agent", "research_agent", "tool_agent"} - {agent_node}
    assert not others & set(done)


def test_a_blocked_intent_from_the_router_answers_with_the_refusal(settings):
    from assistant.agents.nodes.response import REFUSAL

    agent = make_agent(settings, scripted_models(fast=routing_reply("blocked")))
    events = chat(TestClient(create_app(settings, agent=agent)), settings, "Something odd")

    assert activity_nodes(events, "done") == [
        "input_guard",
        "supervisor",
        "response_agent",
        "validator",
    ]
    assert events[-1].data["answer"] == REFUSAL
