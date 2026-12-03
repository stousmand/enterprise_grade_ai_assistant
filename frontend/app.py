"""Streamlit entry point: `uv run streamlit run app.py` (spec §3).

Rendering only; the logic lives in `auth.py`, `state.py` and the clients.
"""

from collections.abc import Iterator

import streamlit as st

from auth import handle_api_error, handle_login, make_client, session_client
from config import get_settings
from components import sidebar
from events import ApiError, Event, FinalEvent, TokenEvent
from state import init_state

st.set_page_config(page_title="Enterprise AI Assistant", layout="wide")

settings = get_settings()
state = st.session_state
init_state(state)


def login_screen() -> None:
    st.title("Enterprise AI Assistant")
    if state.flash:
        st.info(state.flash)
    with st.form("login"):
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        error = handle_login(state, make_client(settings), username, password)
        if error:
            st.error(error)
        else:
            st.rerun()


def answer_text(events: Iterator[Event]) -> Iterator[str]:
    """Placeholder until FE-9: stream the tokens and keep the run's trace link."""
    for event in events:
        if isinstance(event, TokenEvent):
            yield event.text
        elif isinstance(event, FinalEvent):
            state.last_trace_url = event.trace_url


if not state.token:
    login_screen()
    st.stop()

client = session_client(state, settings)
chat, activity = st.columns([3, 2], gap="large")

with activity:
    st.subheader("Agent activity")
    st.caption("Each step the agent takes appears here while it answers.")

with chat:
    st.subheader("Chat")
    prompt = st.chat_input("Ask about policies, incidents, systems...")
    if prompt:
        # Placeholder until FE-9 adds history, activity and the full event handling.
        with st.chat_message("user"):
            st.write(prompt)
        try:
            with st.chat_message("assistant"):
                st.write_stream(answer_text(client.stream_chat(prompt, state.thread_id)))
        except ApiError as error:
            if handle_api_error(state, error):
                st.rerun()
            st.error(error.message)

sidebar.render(state, settings)
