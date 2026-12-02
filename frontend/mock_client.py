"""In-process stand-in for the backend, so the UI runs with no API (spec §8).

`MockClient` implements the same `Client` protocol as `ApiClient` and emits the
same event models, so the UI can't tell them apart. Scenarios are picked by
keyword from `SCENARIOS`, checked in order with the default last; FE-5b adds
its scenarios by inserting rows before the default.
"""

import re
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from api_client import Session
from config import Settings
from events import ActivityEvent, ApiError, Citation, ErrorEvent, Event, FinalEvent, TokenEvent

# username -> (password, role); the same demo users as the backend.
DEMO_USERS = {
    "viewer": ("viewer123", "viewer"),
    "analyst": ("analyst123", "analyst"),
    "admin": ("admin123", "admin"),
}

# Pinecone namespaces each role may search (backend spec §4).
NAMESPACES = {
    "viewer": ["public", "internal"],
    "analyst": ["public", "internal", "confidential"],
    "admin": ["public", "internal", "confidential", "restricted"],
}

_TOKEN_PREFIX = "mock"


@dataclass(frozen=True)
class Turn:
    """What a scenario needs to know about the question being answered."""

    message: str
    thread_id: str
    role: str


@dataclass(frozen=True)
class Feedback:
    run_id: str
    score: int
    comment: str | None


@dataclass(frozen=True)
class Scenario:
    name: str
    keywords: tuple[str, ...]
    run: Callable[[Turn], Iterator[Event]]

    def matches(self, message: str) -> bool:
        text = message.lower()
        return not self.keywords or any(keyword in text for keyword in self.keywords)


def _activity(node: str, status: str, **detail: Any) -> ActivityEvent:
    return ActivityEvent(node=node, status=status, detail=detail, ts=datetime.now(UTC))


def _step(node: str, **detail: Any) -> Iterator[ActivityEvent]:
    """A node starting and finishing, as the real graph reports it."""
    yield _activity(node, "running", **detail)
    yield _activity(node, "done", **detail)


def _tokens(answer: str) -> list[str]:
    """Split into word-sized tokens that join back to exactly `answer`."""
    return re.findall(r"\S+\s*|\s+", answer)


def _guard_and_route(intent: str, route: str) -> Iterator[ActivityEvent]:
    yield from _step("input_guard", verdict="allowed")
    yield from _step("supervisor", intent=intent, route=route)


def _respond(answer: str, citations: list[Citation]) -> Iterator[Event]:
    yield from _step("validator", citations="ok", grounding="pass", retries=0)
    yield _activity("response_agent", "running")
    for token in _tokens(answer):
        yield TokenEvent(text=token)
    yield _activity("response_agent", "done")
    yield FinalEvent(answer=answer, citations=citations, run_id=str(uuid.uuid4()))


# --- Scenarios

_POLICY_CITATIONS = [
    Citation(
        doc_id="POL-014",
        chunk_index=2,
        title="Card Dispute Policy",
        excerpt="Customers may dispute a card transaction within 60 days of the statement date.",
        document_type="policy",
        access_level="public",
        created_date="2025-03-01",
    ),
    Citation(
        doc_id="PRC-031",
        chunk_index=0,
        title="Dispute Handling Procedure",
        excerpt="Disputes above 500 USD require a signed dispute form before a provisional credit is issued.",
        document_type="procedure",
        access_level="internal",
        created_date="2025-06-12",
    ),
]

_POLICY_ANSWER = (
    "Customers can dispute a card transaction within 60 days of the statement date "
    "[POL-014#2]. For amounts above 500 USD, staff need a signed dispute form before "
    "issuing a provisional credit [PRC-031#0]."
)


def rag_answer(turn: Turn) -> Iterator[Event]:
    """Default: a cited policy answer from simple retrieval."""
    yield from _guard_and_route("simple_qa", "retrieval_agent")
    namespaces = NAMESPACES[turn.role]
    yield _activity("retrieval_agent", "running", query=turn.message, namespaces=namespaces)
    yield _activity(
        "retrieval_agent",
        "done",
        namespaces=namespaces,
        hits=12,
        top_k=len(_POLICY_CITATIONS),
        scores={"dense": 0.82, "sparse": 0.64, "rerank": 0.91},
    )
    yield from _respond(_POLICY_ANSWER, _POLICY_CITATIONS)


_INCIDENT_CITATIONS = [
    Citation(
        doc_id="INC-2041",
        chunk_index=1,
        title="Payments Gateway Outage, March",
        excerpt="Root cause: an expired TLS certificate on the card-authorisation gateway.",
        document_type="incident_report",
        access_level="internal",
        created_date="2025-03-18",
    ),
    Citation(
        doc_id="INC-2077",
        chunk_index=0,
        title="Mobile Banking Login Failures",
        excerpt="A certificate rotation job failed silently, so the old certificate expired in production.",
        document_type="incident_report",
        access_level="internal",
        created_date="2025-07-02",
    ),
    Citation(
        doc_id="INC-2102",
        chunk_index=2,
        title="Batch Settlement Delay",
        excerpt="Settlement ran four hours late after a database failover that had not been rehearsed.",
        document_type="incident_report",
        access_level="internal",
        created_date="2025-09-27",
    ),
]

_RESEARCH_ANSWER = (
    "Across this year's incident reports, two themes recur. Certificate management "
    "caused the two largest outages: an expired gateway certificate [INC-2041#1] and "
    "a rotation job that failed silently [INC-2077#0]. Untested failover procedures "
    "caused the settlement delay [INC-2102#2]. Automating certificate expiry alerts "
    "and rehearsing failovers would address most of the impact."
)

_RESEARCH_PLAN = (
    "incidents = search('outage OR incident', filter_by(document_type='incident_report'))\n"
    "findings = [analyze(b, 'root cause') for b in batch(incidents, size=4)]"
)

RESEARCH_BATCHES = 3


def rlm_research(turn: Turn) -> Iterator[Event]:
    """RLM research: explore the catalog, plan, fan out batches, aggregate."""
    yield from _guard_and_route("deep_research", "research_agent")
    yield from _step(
        "research_agent",
        step="explore",
        catalog={"document_types": ["incident_report", "policy", "procedure"], "documents": 11},
    )
    yield from _step("research_agent", step="plan", plan=_RESEARCH_PLAN, batches=RESEARCH_BATCHES)
    for number in range(1, RESEARCH_BATCHES + 1):
        yield from _step(
            "research_agent",
            step=f"batch-{number}",
            batch=number,
            of=RESEARCH_BATCHES,
            depth=1,
            documents=4 if number < RESEARCH_BATCHES else 3,
        )
    yield from _step(
        "research_agent",
        step="aggregate",
        themes=["certificate management", "untested failover"],
        citations=len(_INCIDENT_CITATIONS),
    )
    yield from _respond(_RESEARCH_ANSWER, _INCIDENT_CITATIONS)


# Checked in order; the first match wins and the default (no keywords) is last.
SCENARIOS: list[Scenario] = [
    Scenario("rlm_research", ("summarize", "root cause", "outage"), rlm_research),
    Scenario("rag_answer", (), rag_answer),
]


def select_scenario(message: str) -> Scenario:
    return next(scenario for scenario in SCENARIOS if scenario.matches(message))


def _topic(message: str) -> str:
    text = " ".join(message.split())
    return text if len(text) <= 60 else text[:57] + "..."


# --- Client


class MockClient:
    """Implements `Client` with scripted scenarios; keeps per-thread history in memory.

    Keep one instance per browser session so thread memory survives reruns.
    """

    def __init__(self, stream_delay: float = 0.05, token: str | None = None) -> None:
        self.stream_delay = stream_delay
        self.token = token
        self.feedback: list[Feedback] = []
        self._topics: dict[str, list[str]] = {}

    @classmethod
    def from_settings(cls, settings: Settings, token: str | None = None) -> "MockClient":
        return cls(settings.mock_stream_delay, token)

    @property
    def role(self) -> str | None:
        """The role in the current token; tokens look like `mock.<role>.<random>`."""
        if not self.token:
            return None
        prefix, _, rest = self.token.partition(".")
        role = rest.partition(".")[0]
        return role if prefix == _TOKEN_PREFIX and role in NAMESPACES else None

    def login(self, username: str, password: str) -> Session:
        user = DEMO_USERS.get(username)
        if user is None or user[0] != password:
            raise ApiError("unauthorized", "Invalid username or password.", status=401)
        role = user[1]
        self.token = f"{_TOKEN_PREFIX}.{role}.{uuid.uuid4().hex}"
        return Session(username=username, token=self.token, role=role)

    def stream_chat(self, message: str, thread_id: str) -> Iterator[Event]:
        role = self._require_role()
        earlier = self._topics.setdefault(thread_id, [])
        if earlier:
            yield _activity(
                "memory", "done", update="context", previous_topic=earlier[-1], turns=len(earlier)
            )
        earlier.append(_topic(message))
        turn = Turn(message=message, thread_id=thread_id, role=role)
        for event in select_scenario(message).run(turn):
            if isinstance(event, TokenEvent) and self.stream_delay:
                time.sleep(self.stream_delay)
            yield event

    def resume(self, thread_id: str, approved: bool) -> Iterator[Event]:
        self._require_role()
        # FE-5b adds approval flows; until then nothing is ever waiting to resume.
        yield ErrorEvent(
            code="invalid_request", message="There is no pending action to approve or reject."
        )

    def send_feedback(self, run_id: str, score: int, comment: str | None) -> None:
        self._require_role()
        if score not in (0, 1):
            raise ApiError("invalid_request", "Score must be 0 or 1.", status=422)
        self.feedback.append(Feedback(run_id=run_id, score=score, comment=comment))

    def _require_role(self) -> str:
        role = self.role
        if role is None:
            raise ApiError("unauthorized", "Please sign in again.", status=401)
        return role
