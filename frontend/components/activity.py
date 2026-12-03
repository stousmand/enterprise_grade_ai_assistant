"""Agent activity panel (spec §4.2).

FE-9 version: every event becomes a row. FE-11 adds merging of running/done
rows, formatting per node and the current-state summary.
"""

from typing import Any

import streamlit as st

from events import ActivityEvent

STATUS_ICONS = {
    "running": ":material/progress_activity:",
    "done": ":material/check_circle:",
    "failed": ":material/error:",
    "degraded": ":material/warning:",
}


def merge_activity(activity: list[ActivityEvent], event: ActivityEvent) -> list[ActivityEvent]:
    """The activity log with `event` added. Returns a new list."""
    return [*activity, event]


def _summary(detail: dict[str, Any]) -> str:
    return " · ".join(f"{key}: {value}" for key, value in detail.items())


def render(activity: list[ActivityEvent]) -> None:
    if not activity:
        st.caption("Each step the agent takes appears here while it answers.")
        return
    for event in activity:
        st.markdown(f"{STATUS_ICONS.get(event.status, '')} **{event.node}** {event.status}")
        if event.detail:
            st.caption(_summary(event.detail))
