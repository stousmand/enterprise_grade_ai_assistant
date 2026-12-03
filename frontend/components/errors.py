"""Error states: friendly text, Retry and the degraded banner (spec §6).

Pure helpers; `components/chat.py` renders them under the message they belong to.
"""

from state import State
from stream import Message

DEGRADED_BANNER = "Search is running in fallback mode, so this answer may miss some documents."

_TEXT = {
    "forbidden": "You don't have access to this action.",
    "unreachable": "Couldn't reach the assistant. Check your connection and try again.",
    "timeout": "The assistant took too long to respond. Try again in a moment.",
    "bad_response": "The answer was interrupted. Try again.",
    "blocked": "This request was blocked by the assistant's safety checks.",
    "malformed_event": "The assistant sent a reply the app couldn't read. Try again.",
}

RETRYABLE = frozenset({"unreachable", "timeout", "bad_response", "malformed_event"})


def error_text(code: str, message: str, retry_after: int | None = None) -> str:
    """What to show for an error code; an unknown code shows the server's message."""
    if code == "rate_limited":
        if retry_after:
            unit = "second" if retry_after == 1 else "seconds"
            return f"Too many requests. Please wait {retry_after} {unit} before asking again."
        return "Too many requests. Please wait a moment before asking again."
    return _TEXT.get(code) or message or "Something went wrong."


def is_retryable(code: str) -> bool:
    """Network and stream failures can be retried; refusals and rate limits can't."""
    return code in RETRYABLE


def degraded_banner(message: Message) -> str | None:
    return DEGRADED_BANNER if message.degraded else None


def request_retry(state: State, message: Message) -> None:
    """Drop the failed exchange and queue its prompt to be sent again.

    Only the latest message can be retried, so the history above it never changes.
    """
    messages = state["messages"]
    if not messages or messages[-1] is not message or not message.prompt:
        return
    messages.pop()
    if messages and messages[-1].role == "user" and messages[-1].content == message.prompt:
        messages.pop()
    state["retry_prompt"] = message.prompt
