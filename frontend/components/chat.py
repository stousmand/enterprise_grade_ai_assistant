"""Chat history, citations and feedback (spec §4.1). FE-13 adds the error states."""

from typing import Any

import streamlit as st

from api_client import Client
from auth import SESSION_EXPIRED, handle_api_error
from events import ApiError, Citation
from state import State
from components.errors import degraded_banner, error_text, is_retryable, request_retry
from stream import Message

FEEDBACK_THANKS = "Thanks for your feedback."


# --- pure helpers


def citation_title(citation: Citation) -> str:
    """The expander heading, matching the `[doc_id#chunk]` markers in the answer."""
    return f"{citation.doc_id}#{citation.chunk_index} · {citation.title}"


def citation_meta(citation: Citation) -> str:
    """Document type, date and access level; missing ones are left out."""
    parts = []
    if citation.document_type:
        parts.append(citation.document_type.replace("_", " ").capitalize())
    if citation.created_date:
        parts.append(citation.created_date.isoformat())
    if citation.access_level:
        parts.append(f"Access: {citation.access_level}")
    return " · ".join(parts)


def build_feedback(run_id: str, thumbs_index: int, comment: str | None) -> dict[str, Any]:
    """The `/feedback` body: `st.feedback("thumbs")` gives 1 for up and 0 for down."""
    return {
        "run_id": run_id,
        "score": 1 if thumbs_index == 1 else 0,
        "comment": (comment or "").strip() or None,
    }


def submit_feedback(
    state: State, client: Client, message: Message, thumbs_index: int, comment: str | None
) -> str | None:
    """Send feedback once per answer. Returns a warning to show, or None on success.

    A rated message (or one without a run) is a no-op. Failures never raise; a 401
    also logs out, like any other call.
    """
    if message.rated or message.run_id is None:
        return None
    try:
        client.send_feedback(**build_feedback(message.run_id, thumbs_index, comment))
    except ApiError as error:
        if handle_api_error(state, error):
            return SESSION_EXPIRED
        return f"Couldn't send feedback: {error.message}"
    message.rated = True
    return None


# --- rendering


def render_citations(citations: list[Citation]) -> None:
    for citation in citations:
        with st.expander(citation_title(citation)):
            meta = citation_meta(citation)
            if meta:
                st.caption(meta)
            st.markdown(f"> {citation.excerpt}")


def render_feedback(state: State, client: Client, message: Message) -> None:
    if message.rated:
        st.caption(FEEDBACK_THANKS)
        return
    key = message.run_id
    thumbs = st.feedback("thumbs", key=f"thumbs-{key}")
    if thumbs is None:
        return
    comment = st.text_input("Comment (optional)", key=f"comment-{key}")
    if st.button("Send feedback", key=f"send-{key}"):
        warning = submit_feedback(state, client, message, thumbs, comment)
        if not state.get("token"):
            st.rerun()
        if warning:
            st.warning(warning)
        else:
            st.toast(FEEDBACK_THANKS, icon=":material/thumb_up:")
            st.caption(FEEDBACK_THANKS)


def render_error(state: State, message: Message, latest: bool) -> None:
    error = message.error
    if error is None:
        return
    text = error_text(error.code, error.message, error.retry_after)
    if error.code == "rate_limited":
        st.warning(text, icon=":material/hourglass_top:")
    elif error.code in ("forbidden", "blocked"):
        st.warning(text, icon=":material/block:")
    else:
        st.error(text, icon=":material/cloud_off:")
    if latest and is_retryable(error.code) and message.prompt:
        st.button(
            "Retry",
            key="retry",
            icon=":material/refresh:",
            on_click=request_retry,
            args=(state, message),
        )


def render_message(state: State, client: Client, message: Message, latest: bool = False) -> None:
    with st.chat_message(message.role):
        if banner := degraded_banner(message):
            st.warning(banner, icon=":material/warning:")
        if message.content:
            st.markdown(message.content)
        render_error(state, message, latest)
        render_citations(message.citations)
        if message.run_id:
            render_feedback(state, client, message)


def render_message_text(role: str, text: str) -> None:
    with st.chat_message(role):
        st.markdown(text)


def render_history(messages: list[Message], state: State, client: Client) -> None:
    for position, message in enumerate(messages):
        render_message(state, client, message, latest=position == len(messages) - 1)
