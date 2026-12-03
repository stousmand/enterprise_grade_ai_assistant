"""Sidebar: user and role, conversation controls, trace link (spec §3.1, §4.4)."""

import streamlit as st

from config import Settings
from state import State, logout, reset_conversation

ROLE_LABELS = {"viewer": "Viewer", "analyst": "Analyst", "admin": "Administrator"}

SIGNED_OUT = "You have been signed out."


def role_label(role: str) -> str:
    """The display name for a role; an unknown role is shown unchanged."""
    return ROLE_LABELS.get(role, role)


def trace_link(state: State, settings: Settings) -> str | None:
    """The last run's trace, else the LangSmith project, else None."""
    return state.get("last_trace_url") or settings.langsmith_project_url or None


def render(state: State, settings: Settings) -> None:
    """Draw the sidebar. Call it last, so the trace link includes this run's answer."""
    with st.sidebar:
        st.markdown(f"**{state['username']}**")
        st.caption(role_label(state["role"]))
        if settings.use_mock_api:
            st.badge("Mock API", icon=":material/science:", color="orange")

        st.button(
            "New conversation",
            key="new_conversation",
            on_click=reset_conversation,
            args=(state,),
            width="stretch",
        )
        st.button(
            "Log out",
            key="logout",
            on_click=logout,
            args=(state, SIGNED_OUT),
            width="stretch",
        )

        st.divider()
        link = trace_link(state, settings)
        if link:
            is_run = link == state.get("last_trace_url")
            label = "LangSmith trace" if is_run else "LangSmith project"
            st.link_button(label, link, icon=":material/open_in_new:", width="stretch")
        else:
            st.caption("No trace yet.")
        st.caption(f"Thread `{state['thread_id']}`")
