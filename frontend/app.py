"""Streamlit entry point: `uv run streamlit run app.py` (spec §3).

Rendering only; the logic lives in `auth.py`, `state.py`, `stream.py` and the clients.
"""

from collections.abc import Iterator

import streamlit as st

from auth import handle_login, make_client, session_client
from components import activity as activity_panel
from components import approval
from components import chat as chat_view
from components import sidebar
from config import get_settings
from events import ActivityEvent, TokenEvent
from state import init_state
from stream import Turn, send_prompt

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


if not state.token:
    login_screen()
    st.stop()

client = session_client(state, settings)
chat, activity = st.columns([3, 2], gap="large")

with activity:
    st.subheader("Agent activity")
    activity_box = st.empty()
    with activity_box.container():
        activity_panel.render(state.activity)

with chat:
    st.subheader("Chat")
    chat_view.render_history(state.messages, state, client)
    if state.pending_interrupt:
        approval.render_card(state, state.pending_interrupt)
    live = st.container()  # the turn being streamed, above the input
    prompt = st.chat_input("Ask about policies, incidents, systems...")



def stream_into_page(turns: Iterator[Turn]) -> None:
    """Show tokens and activity as they arrive, then redraw everything from state."""
    with live, st.chat_message("assistant"):
        answer_box = st.empty()
    for turn in turns:
        if isinstance(turn.event, TokenEvent):
            answer_box.markdown(turn.answer + " ▌")
        elif isinstance(turn.event, ActivityEvent):
            with activity_box.container():
                activity_panel.render(state.activity)
    st.rerun()  # the history, sidebar link, approval card, or the login screen


# Each branch streams and then reruns, so at most one of them runs.
if state.resume_decision is not None:
    stream_into_page(approval.run_resume(state, client))
retry, state.retry_prompt = state.retry_prompt, None
prompt = prompt or retry
if prompt:
    with live:
        chat_view.render_message_text("user", prompt)
    stream_into_page(send_prompt(state, client, prompt))

sidebar.render(state, settings)
