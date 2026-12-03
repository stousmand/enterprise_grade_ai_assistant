from datetime import date

import pytest

from auth import SESSION_EXPIRED
from components.chat import (
    build_feedback,
    citation_meta,
    citation_title,
    submit_feedback,
)
from events import ApiError, Citation
from mock_client import MockClient
from state import init_state
from stream import Message


def citation(**overrides) -> Citation:
    fields = dict(
        doc_id="POL-014",
        chunk_index=2,
        title="Card Dispute Policy",
        excerpt="Customers may dispute within 60 days.",
        document_type="policy",
        access_level="public",
        created_date=date(2025, 3, 1),
    )
    return Citation(**{**fields, **overrides})


class FakeClient:
    token = "fake"

    def __init__(self, error: ApiError | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, int, str | None]] = []

    def send_feedback(self, run_id: str, score: int, comment: str | None) -> None:
        self.calls.append((run_id, score, comment))
        if self.error:
            raise self.error


@pytest.fixture
def state() -> dict:
    session: dict = {}
    init_state(session)
    session["token"] = "fake"
    return session


def answer(run_id: str | None = "run-1") -> Message:
    return Message(role="assistant", content="Sixty days.", run_id=run_id)


# --- citations


def test_citation_title_matches_the_answer_marker():
    assert citation_title(citation()) == "POL-014#2 · Card Dispute Policy"


def test_citation_meta_has_type_date_and_access_level():
    meta = citation_meta(citation(document_type="incident_report", access_level="internal"))

    assert meta == "Incident report · 2025-03-01 · Access: internal"


def test_citation_meta_leaves_out_missing_fields():
    assert citation_meta(citation(document_type=None, created_date=None)) == "Access: public"
    assert citation_meta(citation(document_type=None, created_date=None, access_level=None)) == ""


# --- build_feedback


@pytest.mark.parametrize(("thumbs", "score"), [(1, 1), (0, 0)])
def test_build_feedback_maps_thumbs_to_score(thumbs, score):
    assert build_feedback("run-1", thumbs, "Clear") == {
        "run_id": "run-1",
        "score": score,
        "comment": "Clear",
    }


@pytest.mark.parametrize("comment", ["", "   ", None])
def test_build_feedback_empty_comment_is_none(comment):
    assert build_feedback("run-1", 0, comment)["comment"] is None


def test_build_feedback_trims_the_comment():
    assert build_feedback("run-1", 0, "  Missing a source ")["comment"] == "Missing a source"


# --- submit_feedback


def test_submit_feedback_sends_once_and_marks_rated(state):
    client = FakeClient()
    message = answer()

    assert submit_feedback(state, client, message, 0, "Missing a source") is None
    assert message.rated
    assert client.calls == [("run-1", 0, "Missing a source")]

    assert submit_feedback(state, client, message, 1, "again") is None
    assert client.calls == [("run-1", 0, "Missing a source")]


def test_submit_feedback_failure_returns_a_warning(state):
    client = FakeClient(ApiError("unreachable", "Could not reach the server."))
    message = answer()

    warning = submit_feedback(state, client, message, 1, None)

    assert warning == "Couldn't send feedback: Could not reach the server."
    assert not message.rated
    assert state["token"] == "fake"


def test_submit_feedback_can_be_retried_after_a_failure(state):
    client = FakeClient(ApiError("timeout", "Too slow."))
    message = answer()
    submit_feedback(state, client, message, 1, None)

    client.error = None

    assert submit_feedback(state, client, message, 1, None) is None
    assert message.rated
    assert len(client.calls) == 2


def test_submit_feedback_unauthorized_logs_out(state):
    client = FakeClient(ApiError("unauthorized", "expired"))

    warning = submit_feedback(state, client, answer(), 1, None)

    assert warning == SESSION_EXPIRED
    assert state["token"] is None


def test_submit_feedback_without_a_run_is_a_no_op(state):
    client = FakeClient()

    assert submit_feedback(state, client, answer(run_id=None), 1, None) is None
    assert client.calls == []


def test_submit_feedback_reaches_the_mock(state):
    client = MockClient(stream_delay=0)
    client.login("viewer", "viewer123")

    submit_feedback(state, client, answer("run-9"), 1, "")

    assert [(f.run_id, f.score, f.comment) for f in client.feedback] == [("run-9", 1, None)]
