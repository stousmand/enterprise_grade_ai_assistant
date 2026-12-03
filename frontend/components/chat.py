"""Chat history (spec §4.1). FE-10 adds citations and feedback; FE-13 the error states."""

import streamlit as st

from events import InterruptEvent
from stream import Message


def render_message(message: Message) -> None:
    with st.chat_message(message.role):
        if message.content:
            st.markdown(message.content)
        if message.error:
            st.error(message.error.message)


def render_message_text(role: str, text: str) -> None:
    with st.chat_message(role):
        st.markdown(text)


def render_history(messages: list[Message]) -> None:
    for message in messages:
        render_message(message)


def render_pending(interrupt: InterruptEvent) -> None:
    """Shown until FE-12's approval card replaces it."""
    st.info(f"Waiting for approval to run `{interrupt.action}`.")
