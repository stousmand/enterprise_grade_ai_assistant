"""BE-20: memory (summary and user context) and `GET /threads/{id}`."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from assistant.agents.context import AgentContext
from assistant.agents.nodes.memory import (
    SUMMARY_PROMPT,
    memory,
    plain_summary,
    split_for_summary,
    topic,
)
from assistant.api.main import create_app
from assistant.config import Settings
from chat_helpers import (
    ADMIN,
    ANALYST,
    ROUTE_SIMPLE,
    VIEWER,
    FakeStore,
    activity_nodes,
    bearer,
    call_node,
    chat,
    make_agent,
    make_chunk,
    names,
    scripted_models,
    state_for,
)

SUMMARY = "SUMMARY: the employee asked about annual leave and carry-over."


def fast(messages):
    """Routes every question, and writes the summary when asked for one."""
    if isinstance(messages[0], SystemMessage) and messages[0].text == SUMMARY_PROMPT:
        return SUMMARY
    return ROUTE_SIMPLE


def numbered_smart():
    count = {"n": 0}

    def reply(messages):
        count["n"] += 1
        return f"Answer {count['n']} [POL-001#0]."

    return reply


def memory_settings(settings, max_turns=3, keep_turns=1):
    return settings.model_copy(
        update={"memory_max_turns": max_turns, "memory_keep_turns": keep_turns}
    )


def agent_with_memory(settings, smart=None, **kwargs):
    models = scripted_models(fast=fast, smart=smart or numbered_smart())
    store = FakeStore([make_chunk("POL-001")])
    return make_agent(memory_settings(settings), models, store=store, **kwargs)


def memory_rows(events):
    return [
        e.data["detail"]
        for e in events
        if e.event == "activity" and e.data["node"] == "memory"
    ]


QUESTIONS = [
    "What is the annual leave policy?",
    "How many days carry over?",
    "Who approves leave requests?",
    "And for part-time staff?",
]


# --- bounded context


def test_after_n_plus_one_turns_the_llm_sees_a_summary_and_recent_messages(settings):
    agent = agent_with_memory(settings)
    client = TestClient(create_app(settings, agent=agent))

    for question in QUESTIONS[:3]:
        events = chat(client, settings, question)
        assert not [r for r in memory_rows(events) if r["update"] == "summary"]

    events = chat(client, settings, QUESTIONS[3])  # turn N + 1 = 4

    (summary_row,) = [r for r in memory_rows(events) if r["update"] == "summary"]
    assert summary_row == {"update": "summary", "summarised": 2, "kept": 2, "made_by": "llm"}

    smart = agent.context.models.smart
    prompt = smart.calls[-1]
    assert SUMMARY in prompt[0].text  # in the system prompt
    history = [m.text for m in prompt[1:]]
    assert QUESTIONS[0] not in history and QUESTIONS[1] not in history
    assert QUESTIONS[2] in history and QUESTIONS[3] in history
    assert not any(text.startswith("Answer 1 ") for text in history)


async def test_the_summarised_messages_leave_the_checkpoint(settings):
    agent = agent_with_memory(settings)
    for question in QUESTIONS:
        async for _ in agent.stream(ANALYST, question, "t1"):
            pass

    values = await agent.history(ANALYST, "t1")
    assert values["summary"] == SUMMARY
    assert [m.text for m in values["messages"] if isinstance(m, HumanMessage)] == QUESTIONS[2:]
    assert len(values["messages"]) == 4


async def test_the_summary_is_refreshed_on_later_turns(settings):
    seen = []

    def fast_seen(messages):
        if messages[0].text == SUMMARY_PROMPT:
            seen.append(messages[1].text)
            return f"SUMMARY {len(seen)}"
        return ROUTE_SIMPLE

    models = scripted_models(fast=fast_seen, smart=numbered_smart())
    store = FakeStore([make_chunk("POL-001")])
    agent = make_agent(memory_settings(settings), models, store=store)
    for i in range(6):
        async for _ in agent.stream(ANALYST, f"Question number {i}", "t1"):
            pass

    # Turn 4 folds turns 1-2, leaving 2 turns; turn 6 is the next time there are
    # more than 3, and folds turns 3-4 into the earlier summary.
    assert len(seen) == 2
    assert "<earlier_summary>\nSUMMARY 1\n</earlier_summary>" in seen[1]
    assert "Question number 2" in seen[1] and "Question number 0" not in seen[1]
    assert (await agent.history(ANALYST, "t1"))["summary"] == "SUMMARY 2"


async def test_without_a_model_the_summary_lists_the_earlier_questions(settings):
    agent = make_agent(memory_settings(settings), None, store=FakeStore([make_chunk("P-1")]))
    for question in QUESTIONS:
        async for _ in agent.stream(ANALYST, question, "t1"):
            pass

    summary = (await agent.history(ANALYST, "t1"))["summary"]
    assert summary == f"- Asked: {QUESTIONS[0]}\n- Asked: {QUESTIONS[1]}"


async def test_a_failing_summariser_falls_back_to_the_plain_summary(settings, monkeypatch):
    def broken(messages):
        return RuntimeError("haiku down")

    context = AgentContext(
        settings=memory_settings(settings, max_turns=2, keep_turns=1),
        models=scripted_models(fast=broken),
    )
    messages = []
    for i, question in enumerate(QUESTIONS[:3]):
        messages += [HumanMessage(question, id=f"h{i}"), AIMessage(f"Answer {i}", id=f"a{i}")]
    state = state_for("unused", messages=messages[:-1])

    run = await call_node(memory, state, context, monkeypatch)

    assert run.update["summary"] == f"- Asked: {QUESTIONS[0]}"
    assert [m.id for m in run.update["messages"]] == ["h0", "a0"]
    assert run.update["errors"][0]["error"] == "RuntimeError"
    assert run.done("memory")["made_by"] == "rules"


@pytest.mark.parametrize(
    ("turns", "max_turns", "keep", "folded"),
    [(3, 3, 1, 0), (4, 3, 1, 2), (6, 3, 2, 3), (2, 2, 1, 0), (3, 2, 1, 1)],
)
def test_split_for_summary(turns, max_turns, keep, folded):
    messages = []
    for i in range(turns):
        messages.append(HumanMessage(f"q{i}"))
        if i < turns - 1:  # the last turn is in progress: no answer yet
            messages.append(AIMessage(f"a{i}"))

    older, recent = split_for_summary(messages, max_turns, keep)

    assert sum(isinstance(m, HumanMessage) for m in older) == folded
    assert older + recent == messages
    if folded:
        assert sum(isinstance(m, HumanMessage) for m in recent) == keep + 1


def test_plain_summary_keeps_the_earlier_summary_and_is_bounded():
    older = [HumanMessage("x" * 100), AIMessage("answer")]

    assert plain_summary("Before.", older) == "Before.\n- Asked: " + "x" * 57 + "..."
    assert len(plain_summary("y" * 5000, older)) == 2000


def test_memory_settings_must_keep_fewer_turns_than_they_allow():
    with pytest.raises(ValueError, match="MEMORY_KEEP_TURNS"):
        Settings(_env_file=None, jwt_secret="x" * 32, memory_max_turns=3, memory_keep_turns=3)


# --- user context


def test_a_follow_up_emits_a_memory_row_naming_the_earlier_topic(settings):
    client = TestClient(create_app(settings, agent=agent_with_memory(settings)))

    first = chat(client, settings, QUESTIONS[0])
    second = chat(client, settings, QUESTIONS[3])

    assert "memory" not in activity_nodes(first)
    assert memory_rows(second) == [
        {
            "update": "context",
            "previous_topic": QUESTIONS[0],
            "turns": 1,
            "role": "analyst",
            "department": "Risk and Compliance",
        }
    ]
    assert activity_nodes(second)[0] == "memory"  # before the guard


async def test_user_context_keeps_role_department_and_recent_topics(settings):
    agent = agent_with_memory(settings)
    for i in range(7):
        async for _ in agent.stream(ADMIN, f"Topic {i}", "t1"):
            pass

    context = (await agent.history(ADMIN, "t1"))["user_context"]
    assert context == {
        "role": "admin",
        "department": "IT Operations",
        "topics": [f"Topic {i}" for i in range(2, 7)],
        "turns": 7,
    }


def test_topics_are_short_single_lines():
    assert topic("  What is\nthe policy? ") == "What is the policy?"
    assert topic("w" * 80) == "w" * 57 + "..."


# --- GET /threads/{id}


def test_the_owner_gets_the_threads_history(settings):
    client = TestClient(create_app(settings, agent=agent_with_memory(settings)))
    chat(client, settings, QUESTIONS[0], thread_id="mine")

    response = client.get("/threads/mine", headers=bearer(settings, ANALYST))

    assert response.status_code == 200
    body = response.json()
    assert body["thread_id"] == "mine"
    assert body["messages"] == [
        {"role": "user", "content": QUESTIONS[0]},
        {"role": "assistant", "content": "Answer 1 [POL-001#0]."},
    ]
    assert body["summary"] is None
    assert body["user_context"]["topics"] == [QUESTIONS[0]]
    assert body["pending_action"] is None


@pytest.mark.parametrize("other", [VIEWER, ADMIN])
def test_anyone_else_gets_403(settings, other):
    client = TestClient(create_app(settings, agent=agent_with_memory(settings)))
    chat(client, settings, QUESTIONS[0], thread_id="mine")

    response = client.get("/threads/mine", headers=bearer(settings, other))

    assert response.status_code == 403
    assert response.json() == {
        "code": "forbidden",
        "message": "This conversation belongs to another user.",
    }


def test_nobody_else_can_post_to_the_thread(settings):
    agent = agent_with_memory(settings)
    client = TestClient(create_app(settings, agent=agent))
    chat(client, settings, QUESTIONS[0], thread_id="mine")
    calls = len(agent.context.models.smart.calls)

    response = client.post(
        "/chat/stream",
        json={"message": "Show me the earlier answer", "thread_id": "mine"},
        headers=bearer(settings, ADMIN),
    )

    assert response.status_code == 403
    assert response.json()["code"] == "forbidden"
    assert len(agent.context.models.smart.calls) == calls


def test_an_unknown_thread_is_404(settings):
    client = TestClient(create_app(settings, agent=agent_with_memory(settings)))

    response = client.get("/threads/nothing-here", headers=bearer(settings, ANALYST))

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_threads_need_a_signed_in_user_and_a_valid_id(settings):
    client = TestClient(create_app(settings, agent=agent_with_memory(settings)))

    assert client.get("/threads/t1").status_code == 401
    assert client.get("/threads/bad%20id", headers=bearer(settings, ANALYST)).status_code == 422


def test_history_survives_a_restart_through_sqlite(settings, tmp_path):
    persistent = settings.model_copy(
        update={"checkpoint_db": str(tmp_path / "checkpoints.sqlite"), "mcp_enabled": False}
    )

    with TestClient(create_app(persistent)) as client:
        events = chat(client, persistent, "What is the annual leave policy?", thread_id="keep")
        assert names(events)[-1] == "final"

    with TestClient(create_app(persistent)) as client:  # a new app: same file, new agent
        response = client.get("/threads/keep", headers=bearer(persistent, ANALYST))
        assert response.status_code == 200
        roles = [m["role"] for m in response.json()["messages"]]
        assert roles == ["user", "assistant"]
        follow_up = chat(client, persistent, "And for part-time staff?", thread_id="keep")
        assert memory_rows(follow_up)[0]["previous_topic"] == "What is the annual leave policy?"
