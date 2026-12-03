"""Chat history and the stream loop (spec §4.1, §5).

`apply_event` is a pure reducer over one in-flight `Turn` and the session
state; `send_prompt` drives it from a client's stream. The UI only renders.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

from api_client import Client
from auth import handle_api_error
from components.activity import merge_activity
from events import (
    ActivityEvent,
    ApiError,
    Citation,
    ErrorEvent,
    Event,
    FinalEvent,
    InterruptEvent,
    TokenEvent,
)
from state import State


@dataclass
class Message:
    """One chat bubble. Assistant messages carry the run's metadata."""

    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] = field(default_factory=list)
    run_id: str | None = None
    trace_url: str | None = None
    degraded: bool = False
    error: ErrorEvent | None = None  # set when the answer failed; content is the partial text
    prompt: str | None = None  # the question this answers, for Retry (FE-13)
    rated: bool = False  # feedback sent (FE-10)


@dataclass
class Turn:
    """The answer being streamed for one prompt."""

    prompt: str
    answer: str = ""
    event: Event | None = None  # the latest event, for the UI to react to
    done: bool = False


def apply_event(turn: Turn, state: State, event: Event) -> None:
    """Fold one stream event into the turn and the session state."""
    turn.event = event
    match event:
        case TokenEvent():
            turn.answer += event.text
        case ActivityEvent():
            state["activity"] = merge_activity(state["activity"], event)
        case FinalEvent():
            state["messages"].append(
                Message(
                    role="assistant",
                    content=event.answer,
                    citations=event.citations,
                    run_id=event.run_id,
                    trace_url=event.trace_url,
                    degraded=event.degraded,
                    prompt=turn.prompt,
                )
            )
            state["last_trace_url"] = event.trace_url
            turn.done = True
        case InterruptEvent():
            state["pending_interrupt"] = event
            turn.done = True
        case ErrorEvent():
            _fail(turn, state, event)


def _fail(turn: Turn, state: State, error: ErrorEvent) -> None:
    """Keep what arrived, plus the error and the prompt, as an assistant message."""
    state["messages"].append(
        Message(role="assistant", content=turn.answer, error=error, prompt=turn.prompt)
    )
    turn.done = True


def stream_turn(state: State, turn: Turn, events: Iterator[Event]) -> Iterator[Turn]:
    """Apply a stream's events to `turn`, yielding it after each one.

    A 401 logs out; any other `ApiError` (such as a dropped stream) ends the turn
    with an error message that keeps the partial answer. A stream that ends with
    no final, interrupt or error is reported as cut off.
    """
    try:
        for event in events:
            apply_event(turn, state, event)
            yield turn
    except ApiError as error:
        if handle_api_error(state, error):
            return
        failure = ErrorEvent(
            code=error.code, message=error.message, retry_after=error.retry_after
        )
        _fail(turn, state, failure)
        yield turn
        return
    if not turn.done:
        _fail(turn, state, ErrorEvent(code="bad_response", message="The answer was cut off."))
        yield turn


def send_prompt(state: State, client: Client, prompt: str) -> Iterator[Turn]:
    """Send `prompt` on the current thread; yield the turn after every event.

    A new prompt starts a fresh activity log and replaces any pending approval.
    """
    state["messages"].append(Message(role="user", content=prompt))
    state["activity"] = []
    state["pending_interrupt"] = None
    turn = Turn(prompt=prompt)
    yield from stream_turn(state, turn, client.stream_chat(prompt, state["thread_id"]))
