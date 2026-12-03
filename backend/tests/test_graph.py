"""The graph skeleton, checkpointing and node failures (BE-11)."""

import functools
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from assistant.agents import routing
from assistant.agents.graph import build_graph
from assistant.agents.nodes import agent_node, stubs
from assistant.agents.routing import after_guard, after_supervisor, after_validator
from assistant.agents.state import gather, turn_input

import chat_helpers
from chat_helpers import ANALYST, VIEWER, scripted_models


# These tests cover the skeleton and the stream, so they run the stub nodes.
make_agent = functools.partial(chat_helpers.make_agent, nodes=stubs)

async def run(agent, user, message, thread_id="t1"):
    return [event async for event in agent.stream(user, message, thread_id)]


async def state_of(agent, user, thread_id="t1"):
    return await agent.history(user, thread_id)


# --- state


def test_gather_appends_and_none_resets():
    assert gather(None, [1]) == [1]
    assert gather([1], [2, 3]) == [1, 2, 3]
    assert gather([1, 2], None) == []


def test_turn_input_resets_every_per_turn_field():
    update = turn_input(ANALYST, "hi")
    assert update["user"] == {"username": "analyst", "role": "analyst"}
    assert update["errors"] is None and update["findings"] is None
    assert update["answer"] == "" and update["citations"] == [] and update["retries"] == 0
    assert isinstance(update["messages"][0], HumanMessage)


# --- routing


@pytest.mark.parametrize(
    ("guard", "route"),
    [
        ({"verdict": "blocked"}, "response_agent"),
        ({"verdict": "allowed"}, "supervisor"),
        (None, "supervisor"),
    ],
)
def test_after_guard(guard, route):
    assert after_guard({"guard": guard}) == route


@pytest.mark.parametrize(
    ("intent", "route"),
    [
        ("simple_qa", "retrieval_agent"),
        ("deep_research", "research_agent"),
        ("tool_task", "tool_agent"),
        ("blocked", "response_agent"),
        (None, "retrieval_agent"),
        ("nonsense", "retrieval_agent"),
    ],
)
def test_after_supervisor(intent, route):
    assert after_supervisor({"intent": intent}) == route


def test_after_validator_follows_the_validators_decision():
    assert after_validator({"validation": {"passed": False, "retry": True}}) == "response_agent"
    assert after_validator({"validation": {"passed": False, "retry": False}}) == "finish"
    assert after_validator({"validation": {"passed": True}}) == "finish"
    assert after_validator({}) == "finish"


# --- running the stub graph


async def test_stub_graph_runs_every_node_on_the_simple_path(settings):
    agent = make_agent(settings, models=scripted_models(smart="Hello from the stub."))
    events = await run(agent, ANALYST, "What is the dispute window?")

    nodes = [e.node for e in events if e.name == "activity" and e.status == "done"]
    assert nodes == ["input_guard", "supervisor", "retrieval_agent", "response_agent", "validator"]
    assert "".join(e.text for e in events if e.name == "token") == "Hello from the stub."
    assert events[-1].name == "final"
    assert events[-1].answer == "Hello from the stub."


async def test_without_a_model_the_answer_is_canned_and_degraded(settings):
    events = await run(make_agent(settings, models=None), ANALYST, "hi")

    assert events[-1].answer == stubs.OFFLINE_ANSWER
    assert events[-1].degraded is True
    assert "".join(e.text for e in events if e.name == "token") == stubs.OFFLINE_ANSWER


# --- checkpointing with AsyncSqliteSaver


@pytest.fixture
async def sqlite_saver():
    async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
        yield saver


async def test_same_thread_shares_state_and_another_thread_does_not(settings, sqlite_saver):
    agent = make_agent(settings, models=scripted_models(), checkpointer=sqlite_saver)
    await run(agent, ANALYST, "first question", "t1")
    await run(agent, ANALYST, "second question", "t1")
    await run(agent, ANALYST, "other thread", "t2")

    t1 = await state_of(agent, ANALYST, "t1")
    t2 = await state_of(agent, ANALYST, "t2")
    assert [m.text for m in t1["messages"]] == [
        "first question",
        "A scripted answer.",
        "second question",
        "A scripted answer.",
    ]
    assert isinstance(t1["messages"][1], AIMessage)
    assert [m.text for m in t2["messages"]] == ["other thread", "A scripted answer."]


async def test_threads_belong_to_the_user_who_started_them(settings, sqlite_saver):
    from assistant.errors import ForbiddenError

    agent = make_agent(settings, models=scripted_models(), checkpointer=sqlite_saver)
    await run(agent, ANALYST, "analyst's secret question", "shared-id")

    with pytest.raises(ForbiddenError):
        await state_of(agent, VIEWER, "shared-id")
    events = [event async for event in agent.stream(VIEWER, "and mine?", "shared-id")]
    assert [e.name for e in events] == ["error"]
    assert events[0].code == "forbidden"
    assert len((await state_of(agent, ANALYST, "shared-id"))["messages"]) == 2


async def test_per_turn_fields_reset_on_the_next_message(settings, sqlite_saver):
    @agent_node("retrieval_agent")
    async def failing_retrieval(state, runtime):
        raise RuntimeError("store down")

    nodes = stub_nodes(retrieval_agent=failing_retrieval)
    agent = make_agent(settings, scripted_models(), checkpointer=sqlite_saver, nodes=nodes)
    await run(agent, ANALYST, "first")
    assert len((await state_of(agent, ANALYST))["errors"]) == 1

    agent_ok = make_agent(settings, scripted_models(), checkpointer=sqlite_saver)
    await run(agent_ok, ANALYST, "second")
    assert (await state_of(agent_ok, ANALYST))["errors"] == []


# --- failures


def stub_nodes(**overrides):
    nodes = SimpleNamespace(**{name: getattr(stubs, name) for name in dir(stubs)})
    for name, fn in overrides.items():
        setattr(nodes, name, fn)
    return nodes


async def test_a_failing_node_becomes_a_failed_row_and_an_error_entry(settings):
    @agent_node("retrieval_agent")
    async def boom(state, runtime):
        raise RuntimeError("Pinecone exploded")

    agent = make_agent(settings, scripted_models(), nodes=stub_nodes(retrieval_agent=boom))
    events = await run(agent, ANALYST, "hi")

    failed = [e for e in events if e.name == "activity" and e.status == "failed"]
    assert [(e.node, e.detail) for e in failed] == [("retrieval_agent", {"error": "RuntimeError"})]
    assert events[-1].name == "final"  # the run carried on to an answer
    errors = (await state_of(agent, ANALYST))["errors"]
    assert errors == [
        {"node": "retrieval_agent", "error": "RuntimeError", "message": "Pinecone exploded"}
    ]


async def test_a_failing_model_falls_back_to_the_canned_answer(settings):
    models = scripted_models(smart=lambda messages: RuntimeError("overloaded"))
    events = await run(make_agent(settings, models), ANALYST, "hi")

    assert events[-1].name == "final"
    assert events[-1].answer == stubs.OFFLINE_ANSWER
    assert events[-1].degraded is True


async def test_an_unwrapped_crash_becomes_an_error_event(settings):
    async def crash(state, runtime):  # not wrapped in agent_node
        raise RuntimeError("bug")

    agent = make_agent(settings, scripted_models(), nodes=stub_nodes(supervisor=crash))
    events = await run(agent, ANALYST, "hi")

    assert events[-1].name == "error"
    assert events[-1].code == "internal_error"
    assert "bug" not in events[-1].message
    assert not any(e.name == "final" for e in events)


def test_the_graph_has_every_node_from_the_spec():
    nodes = set(build_graph().get_graph().nodes)
    assert {
        "input_guard",
        "supervisor",
        "retrieval_agent",
        "research_agent",
        "tool_agent",
        "hitl",
        "validator",
        "response_agent",
    } <= nodes
    assert routing.MAX_RETRIES == 2
