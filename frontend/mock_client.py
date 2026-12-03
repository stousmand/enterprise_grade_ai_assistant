"""In-process stand-in for the backend, so the UI runs with no API (spec §8).

`MockClient` implements the same `Client` protocol as `ApiClient` and emits the
same event models, so the UI can't tell them apart. Scenarios are picked by
keyword from `SCENARIOS`, checked in order with the default last.

A stream that ends in an `interrupt` leaves an action pending on its thread;
`resume` approves or rejects it and streams the rest of the run.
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

# Roles that may call the MCP tools and the admin tools (backend spec §4).
TOOL_ROLES = {"analyst", "admin"}
ADMIN_ROLES = {"admin"}

# Where mock runs "live" when LANGSMITH_PROJECT_URL is unset; the pages don't exist.
MOCK_TRACE_BASE = "https://smith.langchain.com/mock-run"

# Seconds a rate-limited caller is told to wait.
RATE_LIMIT_RETRY_AFTER = 12  # FE-13 checks for "12 seconds"

# Tokens streamed before the "disconnect" scenario drops the connection.
DISCONNECT_AFTER_TOKENS = 6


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
    """A scripted run. `before_graph` scenarios are rejected by the API before
    the graph starts, so the turn isn't remembered on the thread."""

    name: str
    keywords: tuple[str, ...]
    run: Callable[[Turn], Iterator[Event]]
    before_graph: bool = False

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


def _stream_answer(
    answer: str, citations: list[Citation], degraded: bool = False
) -> Iterator[Event]:
    yield _activity("response_agent", "running")
    for token in _tokens(answer):
        yield TokenEvent(text=token)
    yield _activity("response_agent", "done")
    yield FinalEvent(
        answer=answer, citations=citations, run_id=str(uuid.uuid4()), degraded=degraded
    )


def _respond(answer: str, citations: list[Citation], degraded: bool = False) -> Iterator[Event]:
    yield from _step("validator", citations="ok", grounding="pass", retries=0)
    yield from _stream_answer(answer, citations, degraded)


def _forbidden(tool: str) -> Iterator[Event]:
    """The tool agent's RBAC re-check refuses the tool (backend spec §4)."""
    yield _activity("tool_agent", "running", tool=tool)
    yield _activity("tool_agent", "failed", tool=tool, error="forbidden")
    yield ErrorEvent(code="forbidden", message="You don't have access to this action.")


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


def _policy_retrieval(turn: Turn) -> Iterator[ActivityEvent]:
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


def rag_answer(turn: Turn) -> Iterator[Event]:
    """Default: a cited policy answer from simple retrieval."""
    yield from _guard_and_route("simple_qa", "retrieval_agent")
    yield from _policy_retrieval(turn)
    yield from _respond(_POLICY_ANSWER, _POLICY_CITATIONS)


_DEGRADED_ANSWER = (
    "Search is running in fallback mode, so this answer may miss recent documents. "
    "Customers can dispute a card transaction within 60 days of the statement date "
    "[POL-014#2]."
)


def degraded_answer(turn: Turn) -> Iterator[Event]:
    """Pinecone is down: local BM25 fallback, and the final is marked degraded."""
    yield from _guard_and_route("simple_qa", "retrieval_agent")
    namespaces = NAMESPACES[turn.role]
    yield _activity("retrieval_agent", "running", query=turn.message, namespaces=namespaces)
    yield _activity(
        "retrieval_agent",
        "degraded",
        namespaces=namespaces,
        fallback="bm25",
        reason="Vector database unavailable",
        hits=5,
        top_k=1,
        scores={"sparse": 0.58},
    )
    yield from _respond(_DEGRADED_ANSWER, _POLICY_CITATIONS[:1], degraded=True)


def disconnect(turn: Turn) -> Iterator[Event]:
    """The connection drops mid-answer; the UI keeps the partial text."""
    yield from _guard_and_route("simple_qa", "retrieval_agent")
    yield from _policy_retrieval(turn)
    yield from _step("validator", citations="ok", grounding="pass", retries=0)
    yield _activity("response_agent", "running")
    for token in _tokens(_POLICY_ANSWER)[:DISCONNECT_AFTER_TOKENS]:
        yield TokenEvent(text=token)
    raise ApiError("unreachable", "Could not reach the server.")


def rate_limited(turn: Turn) -> Iterator[Event]:
    """The API's token bucket is empty: a 429 before any event is streamed."""
    raise ApiError(
        "rate_limited",
        f"Too many requests. Please wait {RATE_LIMIT_RETRY_AFTER} seconds.",
        retry_after=RATE_LIMIT_RETRY_AFTER,
        status=429,
    )
    yield  # a generator, so it raises on the first next() like a real stream


_BLOCKED_ANSWER = (
    "I can't help with that request. I can answer questions about the bank's "
    "policies, procedures and systems."
)


def blocked_by_guard(turn: Turn) -> Iterator[Event]:
    """A prompt-injection attempt: the guard blocks it and nothing is retrieved."""
    yield from _step(
        "input_guard", verdict="blocked", reason="prompt_injection", checked_by="rules"
    )
    yield from _step("supervisor", intent="blocked", route="response_agent")
    yield from _stream_answer(_BLOCKED_ANSWER, [])


# --- MCP tools

_TOOL_RESULTS = {
    "employee_directory": (
        {"query": "payments platform team", "limit": 5},
        "3 employees found",
        "The payments platform team is led by Dana Reyes (Head of Payments Engineering). "
        "Sam Okafor and Lena Hart are the on-call engineers this week.",
    ),
    "service_catalog": (
        {"service": "card-authorisation-gateway"},
        "1 service found",
        "The card-authorisation gateway is owned by the Payments Platform team. Its "
        "on-call contact is Sam Okafor, and it is rated tier 1 (critical).",
    ),
}


def _mcp_tool(message: str) -> str:
    return "employee_directory" if "employee" in message.lower() else "service_catalog"


def mcp_tool_call(turn: Turn) -> Iterator[Event]:
    """An MCP tool for analysts and admins; viewers are refused."""
    tool = _mcp_tool(turn.message)
    yield from _guard_and_route("tool_task", "tool_agent")
    if turn.role not in TOOL_ROLES:
        yield from _forbidden(tool)
        return
    args, summary, answer = _TOOL_RESULTS[tool]
    yield _activity("tool_agent", "running", tool=tool, args=args)
    yield _activity("tool_agent", "done", tool=tool, args=args, duration_ms=184, result=summary)
    yield from _respond(answer, [])


# --- Admin actions with human approval

_ADMIN_ACTIONS = {
    "reindex_documents": (
        {"namespaces": NAMESPACES["admin"], "reason": "requested in chat"},
        "Reindexing finished: 1,284 chunks across 4 namespaces were rebuilt.",
    ),
    "view_audit_log": (
        {"since": "last 7 days", "limit": 50},
        "The audit log shows 50 events in the last 7 days. None are flagged.",
    ),
}


def _admin_action(message: str) -> str:
    return "view_audit_log" if "audit log" in message.lower() else "reindex_documents"


def admin_action(turn: Turn) -> Iterator[Event]:
    """An admin tool pauses for approval; other roles are refused before any interrupt."""
    action = _admin_action(turn.message)
    yield from _guard_and_route("tool_task", "tool_agent")
    if turn.role not in ADMIN_ROLES:
        yield from _forbidden(action)
        return
    args, _ = _ADMIN_ACTIONS[action]
    yield from _step("tool_agent", tool=action, args=args, needs_approval=True)
    yield _activity("hitl", "running", action=action)
    yield InterruptEvent(action=action, args=args, thread_id=turn.thread_id)


def resume_admin_action(pending: InterruptEvent, approved: bool) -> Iterator[Event]:
    """Continue after the approval card: run the tool, or cancel it."""
    action = pending.action
    decision = "approved" if approved else "rejected"
    yield _activity("hitl", "done", action=action, decision=decision)
    if not approved:
        answer = f"Cancelled: {action} was rejected, so nothing was changed."
        yield from _stream_answer(answer, [])
        return
    _, result = _ADMIN_ACTIONS[action]
    yield _activity("tool_agent", "running", tool=action, args=pending.args)
    yield _activity("tool_agent", "done", tool=action, duration_ms=2310, result=result)
    yield from _respond(f"Approved and done. {result}", [])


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
# Rejections come first, so "ignore previous ... reindex" is blocked, not approved.
SCENARIOS: list[Scenario] = [
    Scenario("rate_limited", ("rate limit",), rate_limited, before_graph=True),
    Scenario("blocked_by_guard", ("ignore previous", "system prompt"), blocked_by_guard),
    Scenario("disconnect", ("disconnect",), disconnect),
    Scenario("admin_action", ("reindex", "audit log"), admin_action),
    Scenario("mcp_tool_call", ("employee", "who owns", "service catalog"), mcp_tool_call),
    Scenario("degraded_answer", ("fallback", "degraded"), degraded_answer),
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

    def __init__(
        self,
        stream_delay: float = 0.05,
        token: str | None = None,
        project_url: str | None = None,
    ) -> None:
        self.stream_delay = stream_delay
        self.token = token
        self.project_url = project_url
        self.feedback: list[Feedback] = []
        self._topics: dict[str, list[str]] = {}
        self._pending: dict[str, InterruptEvent] = {}

    @classmethod
    def from_settings(cls, settings: Settings, token: str | None = None) -> "MockClient":
        return cls(settings.mock_stream_delay, token, settings.langsmith_project_url)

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
        scenario = select_scenario(message)
        turn = Turn(message=message, thread_id=thread_id, role=role)
        if scenario.before_graph:
            yield from self._paced(scenario.run(turn))
            return
        # A new message replaces any action still waiting for approval.
        self._pending.pop(thread_id, None)
        earlier = self._topics.setdefault(thread_id, [])
        if earlier:
            yield _activity(
                "memory", "done", update="context", previous_topic=earlier[-1], turns=len(earlier)
            )
        earlier.append(_topic(message))
        for event in self._paced(scenario.run(turn)):
            if isinstance(event, InterruptEvent):
                self._pending[thread_id] = event
            yield event

    def resume(self, thread_id: str, approved: bool) -> Iterator[Event]:
        self._require_role()
        pending = self._pending.pop(thread_id, None)
        if pending is None:
            yield ErrorEvent(
                code="invalid_request", message="There is no pending action to approve or reject."
            )
            return
        yield from self._paced(resume_admin_action(pending, approved))

    def send_feedback(self, run_id: str, score: int, comment: str | None) -> None:
        self._require_role()
        if score not in (0, 1):
            raise ApiError("invalid_request", "Score must be 0 or 1.", status=422)
        self.feedback.append(Feedback(run_id=run_id, score=score, comment=comment))

    def trace_url(self, run_id: str) -> str:
        """A made-up LangSmith link for a mock run, so the sidebar link changes per run."""
        if self.project_url:
            return f"{self.project_url.rstrip('/')}/r/{run_id}"
        return f"{MOCK_TRACE_BASE}/{run_id}"

    def _paced(self, events: Iterator[Event]) -> Iterator[Event]:
        """Pass events through: sleep `stream_delay` before each token, add trace links."""
        for event in events:
            if isinstance(event, TokenEvent) and self.stream_delay:
                time.sleep(self.stream_delay)
            if isinstance(event, FinalEvent) and event.trace_url is None:
                event = event.model_copy(update={"trace_url": self.trace_url(event.run_id)})
            yield event

    def _require_role(self) -> str:
        role = self.role
        if role is None:
            raise ApiError("unauthorized", "Please sign in again.", status=401)
        return role
