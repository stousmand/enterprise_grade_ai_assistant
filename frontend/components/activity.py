"""Agent activity panel: a live timeline of what the agent does (spec §4.2).

The logic is in pure functions: `merge_activity` keeps one row per node and
step, `format_activity` turns a row into an icon, label and summary, and
`current_state` reads the agent state shown above the timeline.
"""

from dataclasses import dataclass
from typing import Any

import streamlit as st

from events import ActivityEvent

STATUS_ICONS = {
    "running": ":material/progress_activity:",
    "done": ":material/check_circle:",
    "failed": ":material/error:",
    "degraded": ":material/warning:",
}

NODE_LABELS = {
    "input_guard": "Input guard",
    "supervisor": "Supervisor",
    "retrieval_agent": "Retrieval",
    "research_agent": "Research",
    "tool_agent": "Tool call",
    "hitl": "Approval",
    "validator": "Validator",
    "response_agent": "Response",
    "memory": "Memory",
}


# --- merging rows


def _key(event: ActivityEvent) -> tuple[str, Any]:
    return event.node, event.detail.get("step")


def merge_activity(activity: list[ActivityEvent], event: ActivityEvent) -> list[ActivityEvent]:
    """The timeline with `event` added. Returns a new list.

    An event replaces the latest row for the same node and step while that row is
    still running, keeping the row's place and merging the details, so "running"
    then "done" is one row. Otherwise the event is a new row.
    """
    for position in range(len(activity) - 1, -1, -1):
        row = activity[position]
        if _key(row) == _key(event):
            if row.status != "running":
                break
            merged = event.model_copy(update={"detail": {**row.detail, **event.detail}})
            return [*activity[:position], merged, *activity[position + 1 :]]
    return [*activity, event]


# --- formatting a row


@dataclass(frozen=True)
class ActivityRow:
    icon: str
    label: str
    summary: str


def _short(value: Any, limit: int = 60) -> str:
    text = ", ".join(map(str, value)) if isinstance(value, list | tuple) else str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _args(args: Any) -> str:
    if not isinstance(args, dict) or not args:
        return ""
    return "(" + ", ".join(f"{key}={_short(value, 30)}" for key, value in args.items()) + ")"


def _retrieval(d: dict[str, Any]) -> list[str]:
    parts = []
    if "namespaces" in d:
        parts.append(f"namespaces: {_short(d['namespaces'])}")
    if "filters" in d:
        parts.append(f"filters: {_short(d['filters'])}")
    if "hits" in d:
        parts.append(f"{d['hits']} hits")
    if scores := d.get("scores"):
        parts.append(" ".join(f"{name} {value:.2f}" for name, value in scores.items()))
    if "fallback" in d:
        parts.append(f"fallback: {d['fallback']}")
    if "reason" in d:
        parts.append(str(d["reason"]))
    return parts


def _research(d: dict[str, Any]) -> list[str]:
    step = d.get("step", "")
    if step == "explore" and isinstance(d.get("catalog"), dict):
        return [f"{d['catalog'].get('documents', '?')} documents in the catalog"]
    if step == "plan":
        return [f"plan with {d['batches']} batches" if "batches" in d else "plan written"]
    if step.startswith("batch"):
        parts = [f"batch {d.get('batch', '?')} of {d.get('of', '?')}"]
        if "depth" in d:
            parts.append(f"depth {d['depth']}")
        if "documents" in d:
            parts.append(f"{d['documents']} documents")
        return parts
    if step == "aggregate" and "themes" in d:
        return [f"themes: {_short(d['themes'])}"]
    return []


def _tool(d: dict[str, Any]) -> list[str]:
    parts = [f"{d.get('tool', '?')}{_args(d.get('args'))}"]
    if d.get("needs_approval"):
        parts.append("needs approval")
    if "duration_ms" in d:
        parts.append(f"{d['duration_ms']} ms")
    if "result" in d:
        parts.append(_short(d["result"]))
    if "error" in d:
        parts.append(f"error: {d['error']}")
    return parts


def _summary(event: ActivityEvent) -> list[str]:
    d = event.detail
    match event.node:
        case "input_guard":
            return [str(d.get("verdict", "")), str(d.get("reason", ""))]
        case "supervisor":
            return [f"intent: {d['intent']}" if "intent" in d else "", f"→ {d.get('route', '')}"]
        case "retrieval_agent":
            return _retrieval(d)
        case "research_agent":
            return _research(d)
        case "tool_agent":
            return _tool(d)
        case "hitl":
            return [str(d.get("action", "")), str(d.get("decision", "waiting for approval"))]
        case "validator":
            parts = [f"citations {d['citations']}" if "citations" in d else ""]
            parts.append(f"grounding {d['grounding']}" if "grounding" in d else "")
            parts.append(f"{d['retries']} retries" if d.get("retries") else "")
            return parts
        case "memory":
            return [f"earlier: {_short(d['previous_topic'])}" if "previous_topic" in d else ""]
        case "response_agent":
            return ["writing the answer" if event.status == "running" else "answer complete"]
    return [f"{key}: {_short(value, 30)}" for key, value in d.items()]


def format_activity(event: ActivityEvent) -> ActivityRow:
    label = NODE_LABELS.get(event.node, event.node)
    if step := event.detail.get("step"):
        label = f"{label} · {step}"
    summary = " · ".join(part for part in _summary(event) if part and part != "→ ")
    icon = STATUS_ICONS.get(event.status, ":material/circle:")
    return ActivityRow(icon=icon, label=label, summary=summary)


# --- the agent state above the timeline


@dataclass(frozen=True)
class AgentState:
    status: str  # idle, working, waiting, done or failed
    intent: str | None = None
    route: str | None = None
    plan: str | None = None
    retries: int = 0
    active_node: str | None = None


IDLE = AgentState(status="idle")


def current_state(activity: list[ActivityEvent]) -> AgentState:
    """Intent and route from the supervisor; plan and retries from later steps."""
    if not activity:
        return IDLE
    supervisor = next((e for e in reversed(activity) if e.node == "supervisor"), None)
    plan = next((e.detail["plan"] for e in reversed(activity) if "plan" in e.detail), None)
    retries = max(
        (int(e.detail["retries"]) for e in activity if isinstance(e.detail.get("retries"), int)),
        default=0,
    )
    running = [e for e in activity if e.status == "running"]
    if any(e.node == "hitl" and e.status == "running" for e in activity):
        status = "waiting"
    elif running:
        status = "working"
    elif any(e.status == "failed" for e in activity):
        status = "failed"
    else:
        status = "done"
    return AgentState(
        status=status,
        intent=supervisor.detail.get("intent") if supervisor else None,
        route=supervisor.detail.get("route") if supervisor else None,
        plan=plan,
        retries=retries,
        active_node=running[-1].node if running else None,
    )


# --- rendering


def render_state(state: AgentState) -> None:
    if state.status == "idle":
        st.caption("Idle. Each step the agent takes appears here while it answers.")
        return
    parts = [f"**{state.status.capitalize()}**"]
    if state.active_node:
        parts.append(f"active: `{state.active_node}`")
    if state.intent:
        parts.append(f"intent: `{state.intent}`")
    if state.retries:
        parts.append(f"retries: {state.retries}")
    st.markdown(" · ".join(parts))
    if state.plan:
        with st.expander("Research plan", icon=":material/description:"):
            st.code(state.plan, language="python")


def render(activity: list[ActivityEvent]) -> None:
    render_state(current_state(activity))
    for event in activity:
        row = format_activity(event)
        title = f"**{row.label}**" + (f" — {row.summary}" if row.summary else "")
        with st.expander(title, icon=row.icon):
            st.json(event.model_dump(mode="json"), expanded=True)
