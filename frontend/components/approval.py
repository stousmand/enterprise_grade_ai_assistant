"""Human-in-the-loop approval card (spec §4.3).

`decide` records the user's choice and hides the card; on the next run the app
calls `run_resume`, which sends the decision to `/chat/resume` and streams the
rest of the run on the same thread.
"""

from collections.abc import Iterator

import streamlit as st

from api_client import Client
from events import InterruptEvent
from state import State
from stream import Message, Turn, stream_turn

ACTION_LABELS = {
    "reindex_documents": "Reindex the knowledge base",
    "view_audit_log": "View the audit log",
}


def decide(state: State, approved: bool) -> None:
    """Record approve or reject and hide the card; a no-op with nothing pending."""
    if state.get("pending_interrupt") is None:
        return
    state["resume_decision"] = approved
    state["pending_interrupt"] = None


def _last_prompt(state: State) -> str:
    users = [m for m in state["messages"] if isinstance(m, Message) and m.role == "user"]
    return users[-1].content if users else ""


def run_resume(state: State, client: Client) -> Iterator[Turn]:
    """Send the recorded decision on the current thread and stream the continuation.

    The activity log is kept, so the waiting approval row becomes approved or
    rejected. `resume_decision` is cleared before the stream starts, so a rerun
    never sends the decision twice.
    """
    approved = state.get("resume_decision")
    if approved is None:
        return
    state["resume_decision"] = None
    turn = Turn(prompt=_last_prompt(state))
    yield from stream_turn(state, turn, client.resume(state["thread_id"], approved))


def action_label(action: str) -> str:
    return ACTION_LABELS.get(action, action.replace("_", " ").capitalize())


def render_card(state: State, interrupt: InterruptEvent) -> None:
    with st.container(border=True):
        st.markdown(f":material/approval: **Approval needed:** {action_label(interrupt.action)}")
        st.caption(f"The assistant wants to run `{interrupt.action}` with these arguments:")
        st.json(interrupt.args, expanded=True)
        approve, reject = st.columns(2)
        approve.button(
            "Approve",
            key="approve",
            type="primary",
            icon=":material/check:",
            on_click=decide,
            args=(state, True),
            width="stretch",
        )
        reject.button(
            "Reject",
            key="reject",
            icon=":material/close:",
            on_click=decide,
            args=(state, False),
            width="stretch",
        )
