import pytest

from components.errors import (
    DEGRADED_BANNER,
    degraded_banner,
    error_text,
    is_retryable,
    request_retry,
)
from events import ErrorEvent, TokenEvent
from state import init_state
from stream import Message, Turn, apply_event


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("forbidden", "You don't have access to this action."),
        ("unreachable", "Couldn't reach the assistant. Check your connection and try again."),
        ("timeout", "The assistant took too long to respond. Try again in a moment."),
        ("blocked", "This request was blocked by the assistant's safety checks."),
    ],
)
def test_error_text_for_known_codes(code, expected):
    assert error_text(code, "server text") == expected


def test_rate_limited_names_the_wait():
    assert "12 seconds" in error_text("rate_limited", "Too many requests.", 12)
    assert "1 second " in error_text("rate_limited", "", 1)
    assert "a moment" in error_text("rate_limited", "", None)


def test_unknown_code_falls_back_to_the_message():
    assert error_text("llm_unavailable", "The language model is unavailable.") == (
        "The language model is unavailable."
    )
    assert error_text("mystery", "") == "Something went wrong."


@pytest.mark.parametrize("code", ["unreachable", "timeout", "bad_response", "malformed_event"])
def test_network_and_stream_failures_are_retryable(code):
    assert is_retryable(code)


@pytest.mark.parametrize("code", ["forbidden", "rate_limited", "blocked", "unauthorized", "x"])
def test_refusals_are_not_retryable(code):
    assert not is_retryable(code)


def test_error_after_three_tokens_keeps_the_partial_answer_error_and_prompt():
    state: dict = {}
    init_state(state)
    turn = Turn(prompt="dispute policy")
    for text in ("Customers ", "can ", "dispute "):
        apply_event(turn, state, TokenEvent(text=text))

    apply_event(turn, state, ErrorEvent(code="unreachable", message="dropped"))

    (message,) = state["messages"]
    assert message.content == "Customers can dispute "
    assert message.error.code == "unreachable"
    assert message.prompt == "dispute policy"


def test_degraded_banner_only_when_degraded():
    answer = Message(role="assistant", content="x", run_id="r")

    assert degraded_banner(answer) is None
    assert degraded_banner(Message(role="assistant", content="x", degraded=True)) == (
        DEGRADED_BANNER
    )


# --- request_retry


def failed_exchange() -> tuple[dict, Message]:
    state: dict = {}
    init_state(state)
    failed = Message(
        role="assistant",
        content="partial",
        error=ErrorEvent(code="unreachable", message="x"),
        prompt="dispute policy",
    )
    state["messages"] = [
        Message(role="user", content="earlier"),
        Message(role="assistant", content="fine", run_id="r1"),
        Message(role="user", content="dispute policy"),
        failed,
    ]
    return state, failed


def test_retry_drops_the_failed_exchange_and_queues_the_prompt():
    state, failed = failed_exchange()

    request_retry(state, failed)

    assert [m.content for m in state["messages"]] == ["earlier", "fine"]
    assert state["retry_prompt"] == "dispute policy"


def test_retry_only_applies_to_the_latest_message():
    state, failed = failed_exchange()
    state["messages"].append(Message(role="user", content="newer"))

    request_retry(state, failed)

    assert len(state["messages"]) == 5
    assert state["retry_prompt"] is None


def test_retry_without_a_prompt_does_nothing():
    state, failed = failed_exchange()
    failed.prompt = None

    request_retry(state, failed)

    assert len(state["messages"]) == 4
