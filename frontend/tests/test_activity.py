from datetime import UTC, datetime

import pytest

from components.activity import (
    IDLE,
    NODE_LABELS,
    STATUS_ICONS,
    current_state,
    format_activity,
    merge_activity,
)
from events import ActivityEvent
from mock_client import MockClient


def event(node: str, status: str = "done", **detail) -> ActivityEvent:
    return ActivityEvent(node=node, status=status, detail=detail, ts=datetime.now(UTC))


# --- merge_activity


def test_running_then_done_for_the_same_node_and_step_is_one_row():
    rows = merge_activity([], event("retrieval_agent", "running", query="leave"))

    rows = merge_activity(rows, event("retrieval_agent", "done", hits=12))

    (row,) = rows
    assert row.status == "done"
    assert row.detail == {"query": "leave", "hits": 12}


def test_different_steps_are_separate_rows():
    rows: list[ActivityEvent] = []
    for step in ("plan", "batch-1", "batch-2"):
        rows = merge_activity(rows, event("research_agent", "running", step=step))
        rows = merge_activity(rows, event("research_agent", "done", step=step))

    assert [(r.detail["step"], r.status) for r in rows] == [
        ("plan", "done"),
        ("batch-1", "done"),
        ("batch-2", "done"),
    ]


def test_a_new_run_after_done_is_appended():
    rows = [event("tool_agent", "done", tool="reindex_documents")]

    rows = merge_activity(rows, event("tool_agent", "running", tool="reindex_documents"))

    assert [r.status for r in rows] == ["done", "running"]


def test_merge_keeps_the_rows_position():
    rows = [event("supervisor", "running"), event("memory", "done")]

    rows = merge_activity(rows, event("supervisor", "done", intent="simple_qa"))

    assert [r.node for r in rows] == ["supervisor", "memory"]
    assert rows[0].status == "done"


def test_failed_and_degraded_replace_a_running_row():
    rows = [event("retrieval_agent", "running"), event("tool_agent", "running")]

    rows = merge_activity(rows, event("retrieval_agent", "degraded"))
    rows = merge_activity(rows, event("tool_agent", "failed", error="forbidden"))

    assert [r.status for r in rows] == ["degraded", "failed"]


def test_merge_returns_a_new_list():
    rows = [event("supervisor", "running")]

    merged = merge_activity(rows, event("supervisor", "done"))

    assert merged is not rows
    assert rows[0].status == "running"


def test_the_mock_streams_collapse_to_one_row_per_step():
    client = MockClient(stream_delay=0)
    client.login("analyst", "analyst123")
    rows: list[ActivityEvent] = []
    for item in client.stream_chat("summarize the outages", "t"):
        if isinstance(item, ActivityEvent):
            rows = merge_activity(rows, item)

    assert all(r.status == "done" for r in rows)
    steps = [r.detail.get("step") for r in rows if r.node == "research_agent"]
    assert steps == ["explore", "plan", "batch-1", "batch-2", "batch-3", "aggregate"]
    assert len(rows) == len({(r.node, r.detail.get("step")) for r in rows})


# --- format_activity


@pytest.mark.parametrize("status", ["running", "done", "failed", "degraded"])
@pytest.mark.parametrize("node", list(NODE_LABELS))
def test_each_node_and_status_gets_its_icon_and_label(node, status):
    row = format_activity(event(node, status))

    assert row.icon == STATUS_ICONS[status]
    assert row.label == NODE_LABELS[node]


def test_unknown_node_and_detail_are_shown_as_they_are():
    row = format_activity(event("planner", "done", depth=2))

    assert row.label == "planner"
    assert row.summary == "depth: 2"


def test_tool_details_are_summarised():
    row = format_activity(
        event(
            "tool_agent",
            tool="service_catalog",
            args={"service": "card-authorisation-gateway"},
            duration_ms=184,
            result="1 service found",
        )
    )

    assert row.summary == (
        "service_catalog(service=card-authorisation-gateway) · 184 ms · 1 service found"
    )


def test_tool_error_is_summarised():
    failed = event("tool_agent", "failed", tool="employee_directory", error="forbidden")

    row = format_activity(failed)

    assert row.summary == "employee_directory · error: forbidden"


def test_retrieval_details_are_summarised():
    row = format_activity(
        event(
            "retrieval_agent",
            namespaces=["public", "internal"],
            hits=12,
            scores={"dense": 0.82, "sparse": 0.64, "rerank": 0.91},
        )
    )

    assert row.summary == (
        "namespaces: public, internal · 12 hits · dense 0.82 sparse 0.64 rerank 0.91"
    )


def test_degraded_retrieval_names_the_fallback():
    row = format_activity(
        event("retrieval_agent", "degraded", fallback="bm25", reason="Vector database unavailable")
    )

    assert row.summary == "fallback: bm25 · Vector database unavailable"
    assert row.icon == STATUS_ICONS["degraded"]


@pytest.mark.parametrize(
    ("detail", "label", "summary"),
    [
        ({"step": "plan", "batches": 3}, "Research · plan", "plan with 3 batches"),
        (
            {"step": "batch-2", "batch": 2, "of": 3, "depth": 1, "documents": 4},
            "Research · batch-2",
            "batch 2 of 3 · depth 1 · 4 documents",
        ),
        (
            {"step": "aggregate", "themes": ["certificates", "failover"]},
            "Research · aggregate",
            "themes: certificates, failover",
        ),
        ({"step": "explore", "catalog": {"documents": 11}}, "Research · explore",
         "11 documents in the catalog"),
    ],
)
def test_research_steps_are_summarised(detail, label, summary):
    row = format_activity(event("research_agent", **detail))

    assert (row.label, row.summary) == (label, summary)


@pytest.mark.parametrize(
    ("node", "detail", "summary"),
    [
        ("input_guard", {"verdict": "blocked", "reason": "prompt_injection"},
         "blocked · prompt_injection"),
        ("supervisor", {"intent": "simple_qa", "route": "retrieval_agent"},
         "intent: simple_qa · → retrieval_agent"),
        ("validator", {"citations": "ok", "grounding": "pass", "retries": 1},
         "citations ok · grounding pass · 1 retries"),
        ("hitl", {"action": "reindex_documents"}, "reindex_documents · waiting for approval"),
        ("hitl", {"action": "reindex_documents", "decision": "approved"},
         "reindex_documents · approved"),
        ("memory", {"previous_topic": "dispute policy", "turns": 1}, "earlier: dispute policy"),
    ],
)
def test_other_nodes_are_summarised(node, detail, summary):
    assert format_activity(event(node, **detail)).summary == summary


def test_long_values_are_shortened():
    row = format_activity(event("memory", previous_topic="x" * 200))

    assert len(row.summary) < 80
    assert row.summary.endswith("…")


# --- current_state


def test_empty_activity_is_idle():
    assert current_state([]) == IDLE
    assert IDLE.status == "idle"


def test_state_reads_intent_route_and_retries():
    rows = [
        event("input_guard"),
        event("supervisor", intent="deep_research", route="research_agent", retries=2),
        event("research_agent", "running", step="batch-1"),
    ]

    state = current_state(rows)

    assert (state.intent, state.route, state.retries) == ("deep_research", "research_agent", 2)
    assert state.status == "working"
    assert state.active_node == "research_agent"


def test_state_takes_retries_from_the_validator_too():
    rows = [event("supervisor", intent="simple_qa"), event("validator", retries=1)]

    assert current_state(rows).retries == 1


def test_state_shows_the_research_plan():
    rows = [
        event("supervisor", intent="deep_research"),
        event("research_agent", step="plan", plan="x = 1"),
    ]

    assert current_state(rows).plan == "x = 1"


@pytest.mark.parametrize(
    ("rows", "status"),
    [
        ([event("supervisor"), event("response_agent")], "done"),
        ([event("supervisor"), event("tool_agent", "failed")], "failed"),
        ([event("supervisor"), event("hitl", "running", action="reindex_documents")], "waiting"),
    ],
)
def test_state_status(rows, status):
    assert current_state(rows).status == status
