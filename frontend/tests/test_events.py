import json
from datetime import date, datetime

import pytest

from events import (
    ActivityEvent,
    ApiError,
    Citation,
    ErrorEvent,
    FinalEvent,
    InterruptEvent,
    TokenEvent,
    parse_event,
)

CITATION = {
    "doc_id": "POL-007",
    "chunk_index": 3,
    "title": "Annual leave policy",
    "excerpt": "Employees accrue 25 days of annual leave.",
    "document_type": "policy",
    "access_level": "internal",
    "created_date": "2026-03-01",
}

VALID_EVENTS = [
    ("token", {"text": "The leave "}, TokenEvent, {"text": "The leave "}),
    (
        "activity",
        {
            "node": "retrieval_agent",
            "status": "done",
            "detail": {"hits": 5},
            "ts": "2026-12-02T10:15:00Z",
        },
        ActivityEvent,
        {"node": "retrieval_agent", "status": "done", "detail": {"hits": 5}},
    ),
    (
        "interrupt",
        {"action": "reindex_documents", "args": {"scope": "all"}, "thread_id": "t-1"},
        InterruptEvent,
        {"action": "reindex_documents", "args": {"scope": "all"}, "thread_id": "t-1"},
    ),
    (
        "final",
        {
            "answer": "25 days [POL-007#3]",
            "citations": [CITATION],
            "run_id": "run-1",
            "trace_url": "https://smith.example/r/run-1",
            "degraded": True,
        },
        FinalEvent,
        {"answer": "25 days [POL-007#3]", "run_id": "run-1", "degraded": True},
    ),
    (
        "error",
        {"code": "rate_limited", "message": "Too many requests", "retry_after": 12},
        ErrorEvent,
        {"code": "rate_limited", "message": "Too many requests", "retry_after": 12},
    ),
]


@pytest.mark.parametrize(("name", "payload", "model", "expected"), VALID_EVENTS)
def test_valid_payload_parses_to_model(name, payload, model, expected):
    event = parse_event(name, json.dumps(payload))

    assert isinstance(event, model)
    for field, value in expected.items():
        assert getattr(event, field) == value


def test_activity_ts_is_parsed_as_datetime():
    payload = {"node": "supervisor", "status": "running", "ts": "2026-12-02T10:15:00Z"}

    event = parse_event("activity", json.dumps(payload))

    assert isinstance(event.ts, datetime)
    assert event.detail == {}


def test_final_with_two_citations():
    second = {**CITATION, "chunk_index": 4}
    payload = {"answer": "a", "citations": [CITATION, second], "run_id": "run-1"}

    event = parse_event("final", json.dumps(payload))

    assert len(event.citations) == 2
    assert all(isinstance(c, Citation) for c in event.citations)
    assert event.citations[0].created_date == date(2026, 3, 1)
    assert event.citations[1].chunk_index == 4


def test_final_without_degraded_defaults_to_false():
    event = parse_event("final", json.dumps({"answer": "a", "run_id": "run-1"}))

    assert event.degraded is False
    assert event.citations == []
    assert event.trace_url is None


def test_citation_optional_metadata_can_be_missing():
    minimal = {"doc_id": "D1", "chunk_index": 0, "title": "T", "excerpt": "E"}
    payload = {"answer": "a", "citations": [minimal], "run_id": "run-1"}

    citation = parse_event("final", json.dumps(payload)).citations[0]

    assert citation.document_type is None
    assert citation.access_level is None
    assert citation.created_date is None


def test_activity_with_unknown_status_is_malformed():
    payload = {"node": "supervisor", "status": "exploded", "ts": "2026-12-02T10:15:00Z"}

    event = parse_event("activity", json.dumps(payload))

    assert isinstance(event, ErrorEvent)
    assert event.code == "malformed_event"


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("token", "{not json"),
        ("final", "[1, 2]"),
        ("token", json.dumps({"wrong": "field"})),
    ],
)
def test_malformed_input_becomes_error_event(name, data):
    event = parse_event(name, data)

    assert isinstance(event, ErrorEvent)
    assert event.code == "malformed_event"
    assert name in event.message


def test_unknown_event_name_is_ignored():
    assert parse_event("ping", "{}") is None


def test_dict_payload_is_accepted():
    assert parse_event("token", {"text": "hi"}) == TokenEvent(text="hi")


def test_unknown_fields_are_ignored():
    event = parse_event("token", json.dumps({"text": "hi", "extra": 1}))

    assert event == TokenEvent(text="hi")


def test_api_error_from_event_keeps_retry_after():
    event = ErrorEvent(code="rate_limited", message="Slow down", retry_after=12)

    error = ApiError.from_event(event)

    assert isinstance(error, Exception)
    assert error.code == "rate_limited"
    assert error.message == "Slow down"
    assert error.retry_after == 12
    assert error.status is None


def test_api_error_message_defaults_to_code():
    error = ApiError("unreachable")

    assert error.message == "unreachable"
    assert str(error) == "unreachable"
