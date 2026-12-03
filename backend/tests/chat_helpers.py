"""Helpers for the agent and chat-stream tests: build an agent, call the API, read SSE."""

import json
from dataclasses import dataclass
from typing import Any

from fastapi.testclient import TestClient
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from assistant.agents.context import AgentContext
from assistant.agents.graph import build_graph
from assistant.agents.llm import Models
from assistant.agents.stream import ChatAgent
from assistant.config import Settings
from assistant.retrieval.ingest import Catalog
from assistant.retrieval.search import VectorStore
from assistant.security.auth import User, create_access_token
from fake_llm import ScriptedChatModel, replies

VIEWER = User(username="viewer", role="viewer")
ANALYST = User(username="analyst", role="analyst")
ADMIN = User(username="admin", role="admin")


ROUTE_SIMPLE = '{"intent": "simple_qa", "plan": "Search the policies and answer."}'


def scripted_models(fast: Any = ROUTE_SIMPLE, smart: Any = "A scripted answer.") -> Models:
    """Fast and smart scripted models; each argument is a reply function or a fixed reply."""

    def model(reply: Any) -> ScriptedChatModel:
        return ScriptedChatModel(reply=reply if callable(reply) else replies(reply))

    return Models(fast=model(fast), smart=model(smart))


def make_agent(
    settings: Settings,
    models: Models | None = None,
    store: VectorStore | None = None,
    catalog: Catalog | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    nodes: Any = None,
) -> ChatAgent:
    context = AgentContext(settings=settings, models=models, store=store, catalog=catalog)
    kwargs = {"nodes": nodes} if nodes is not None else {}
    graph = build_graph(checkpointer or InMemorySaver(), **kwargs)
    return ChatAgent(graph, context)


def bearer(settings: Settings, user: User) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user, settings)}"}


@dataclass
class Sse:
    event: str
    data: dict[str, Any]


def parse_sse(body: str) -> list[Sse]:
    """The events in an SSE body; comment lines (keep-alive pings) are skipped."""
    events = []
    for frame in body.replace("\r\n", "\n").split("\n\n"):
        name, data = None, []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:") :].strip())
        if name:
            events.append(Sse(name, json.loads("\n".join(data))))
    return events


def chat(
    client: TestClient,
    settings: Settings,
    message: str,
    thread_id: str = "t1",
    user: User = ANALYST,
) -> list[Sse]:
    response = client.post(
        "/chat/stream",
        json={"message": message, "thread_id": thread_id},
        headers=bearer(settings, user),
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_sse(response.text)


def names(events: list[Sse]) -> list[str]:
    return [event.event for event in events]


def activity_nodes(events: list[Sse], status: str | None = None) -> list[str]:
    return [
        e.data["node"]
        for e in events
        if e.event == "activity" and (status is None or e.data["status"] == status)
    ]


def answer_text(events: list[Sse]) -> str:
    return "".join(e.data["text"] for e in events if e.event == "token")


def final(events: list[Sse]) -> dict[str, Any]:
    (event,) = [e for e in events if e.event == "final"]
    return event.data


# --- calling one node directly


@dataclass
class NodeRun:
    update: dict[str, Any]
    activities: list[dict[str, Any]]
    tokens: list[str]

    def done(self, node: str) -> dict[str, Any]:
        """The detail of the node's last `done` (or `degraded`) row."""
        rows = [
            a for a in self.activities if a["node"] == node and a["status"] in ("done", "degraded")
        ]
        return rows[-1]["detail"]


async def call_node(
    node: Any, state: dict[str, Any], context: AgentContext, monkeypatch: Any
) -> NodeRun:
    """Run one node outside the graph, capturing what it publishes."""
    from langgraph.runtime import Runtime

    from assistant.agents import events

    published: list[dict[str, Any]] = []
    monkeypatch.setattr(events, "_write", published.append)
    update = await node(state, Runtime(context=context))
    activities = [p[events.ACTIVITY] for p in published if events.ACTIVITY in p]
    tokens = [p[events.TOKEN] for p in published if events.TOKEN in p]
    return NodeRun(update or {}, activities, tokens)


def state_for(message: str, user: User = ANALYST, **fields: Any) -> dict[str, Any]:
    """A state as the graph sees it at the start of a turn, plus any `fields`."""
    from assistant.agents.state import turn_input

    state = turn_input(user, message)
    state["errors"] = []
    state["findings"] = []
    return {**state, **fields}


# --- a fake document store


class FakeStore:
    """Implements `VectorStore`: returns the given chunks and records each search.

    Unlike the real stores it does no namespace filtering, so tests can check that
    the agent never trusts the store alone.
    """

    def __init__(self, chunks: list[Any], degraded: bool = False) -> None:
        self.chunks = chunks
        self.degraded = degraded
        self.searches: list[dict[str, Any]] = []

    async def search(self, query, user, top_k=5, filters=None):
        from assistant.retrieval.search import SearchHit, SearchResult
        from assistant.security.rbac import namespaces_for

        self.searches.append({"query": query, "user": user, "top_k": top_k, "filters": filters})
        hits = [
            SearchHit(chunk=chunk, score=1.0 - i / 10, retrieval_score=0.5)
            for i, chunk in enumerate(self.chunks[:top_k])
        ]
        namespaces = list(namespaces_for(user))
        return SearchResult(hits=hits, namespaces=namespaces, degraded=self.degraded)


def make_chunk(doc_id: str, chunk_index: int = 0, access_level: str = "public", **fields: Any):
    from datetime import date

    from assistant.retrieval.ingest import Chunk

    values = {
        "doc_id": doc_id,
        "chunk_index": chunk_index,
        "title": f"Title of {doc_id}",
        "department": "Operations",
        "document_type": "policy",
        "access_level": access_level,
        "created_date": date(2026, 3, 1),
        "source_path": f"policies/{doc_id.lower()}.md",
        "text": f"Text of {doc_id} chunk {chunk_index}.",
    }
    return Chunk(**{**values, **fields})
