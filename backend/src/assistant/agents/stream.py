"""Run the graph for one message and turn its output into SSE events (spec §3).

`graph.astream(stream_mode=["updates", "messages", "custom"])` gives three kinds
of chunk, mapped like this:

| Mode | Chunk | Event |
|------|-------|-------|
| custom | `{"activity": {...}}` from `events.activity()` | `activity` |
| custom | `{"token": text}` from `events.token()` | `token` |
| messages | an LLM chunk from the `response_agent` node | `token` |
| updates | `{"__interrupt__": (Interrupt, ...)}` | `interrupt` |

After the run, the final state gives the `final` event. An `AssistantError` a node
lets through (a refused tool is `forbidden`) becomes an `error` event with its own
code; any other exception becomes `internal_error`, so the stream always ends cleanly.
"""

import uuid
from collections.abc import AsyncIterator
from typing import Any

import structlog
from langchain_core.messages import AIMessageChunk
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from assistant.agents.context import AgentContext
from assistant.agents.events import (
    ACTIVITY,
    TOKEN,
    ActivityEvent,
    Citation,
    ErrorEvent,
    Event,
    FinalEvent,
    InterruptEvent,
    TokenEvent,
)
from assistant.agents.state import turn_input
from assistant.errors import AssistantError, ForbiddenError
from assistant.security.auth import User

log = structlog.get_logger(__name__)

STREAM_MODES = ["updates", "messages", "custom"]

# Only the answer streams to the user; the guard's, router's and validator's LLM
# calls stay internal.
ANSWER_NODE = "response_agent"

# Tag an LLM call with this to keep its tokens out of the stream (e.g. a retry).
NO_STREAM_TAG = "no_stream"

UNEXPECTED = "The assistant hit an unexpected error. Please try again."


OTHER_USERS_THREAD = "This conversation belongs to another user."


def to_events(mode: str, chunk: Any, thread_id: str) -> list[Event]:
    """The SSE events for one `astream` chunk (often none)."""
    if mode == "custom" and isinstance(chunk, dict):
        if ACTIVITY in chunk:
            return [ActivityEvent.model_validate(chunk[ACTIVITY])]
        if TOKEN in chunk:
            return [TokenEvent(text=chunk[TOKEN])]
    elif mode == "messages":
        message, metadata = chunk
        if (
            isinstance(message, AIMessageChunk)
            and metadata.get("langgraph_node") == ANSWER_NODE
            and NO_STREAM_TAG not in (metadata.get("tags") or [])
            and message.text
        ):
            return [TokenEvent(text=message.text)]
    elif mode == "updates" and isinstance(chunk, dict) and "__interrupt__" in chunk:
        events: list[Event] = []
        for pending in chunk["__interrupt__"]:
            value = pending.value if isinstance(pending.value, dict) else {}
            events.append(
                InterruptEvent(
                    action=str(value.get("action", "unknown")),
                    args=value.get("args") or {},
                    thread_id=thread_id,
                )
            )
        return events
    return []


def final_event(values: dict[str, Any], run_id: str) -> FinalEvent:
    return FinalEvent(
        answer=values.get("answer", ""),
        citations=[Citation.model_validate(c) for c in values.get("citations", [])],
        run_id=run_id,
        trace_url=None,  # set once LangSmith run links are wired (observability tickets)
        degraded=bool(values.get("degraded")),
    )


class ChatAgent:
    """The compiled graph plus its context: what the chat routes call."""

    def __init__(self, graph: CompiledStateGraph, context: AgentContext) -> None:
        self.graph = graph
        self.context = context

    def config(self, user: User, thread_id: str, run_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "run_id": uuid.UUID(run_id),
            "metadata": {"user": user.username, "role": user.role, "thread_id": thread_id},
        }

    async def _values(self, thread_id: str) -> dict[str, Any]:
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": thread_id}})
        return snapshot.values or {}

    async def owner(self, thread_id: str) -> str | None:
        """Who started the thread, or None if it doesn't exist yet."""
        return ((await self._values(thread_id)).get("user") or {}).get("username")

    async def check_owner(self, user: User, thread_id: str) -> None:
        """Raise `ForbiddenError` if someone else started the thread (a new one is fine)."""
        owner = await self.owner(thread_id)
        if owner is not None and owner != user.username:
            log.warning("thread_forbidden", thread_id=thread_id, owner=owner)
            raise ForbiddenError(OTHER_USERS_THREAD)

    async def _refuse_other_users(self, user: User, thread_id: str) -> ErrorEvent | None:
        """The routes check first and answer 403; this guards any other caller."""
        try:
            await self.check_owner(user, thread_id)
        except ForbiddenError as exc:
            return ErrorEvent(code=exc.code, message=exc.message)
        return None

    async def stream(self, user: User, message: str, thread_id: str) -> AsyncIterator[Event]:
        """Run one turn and yield its events, ending with `final`, `interrupt` or `error`."""
        if (refused := await self._refuse_other_users(user, thread_id)) is not None:
            yield refused
            return
        async for event in self._run(turn_input(user, message), user, thread_id):
            yield event

    async def pending_action(self, user: User, thread_id: str) -> dict[str, Any] | None:
        """The `{action, args}` the thread is waiting on, or None if it isn't interrupted."""
        await self.check_owner(user, thread_id)
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": thread_id}})
        for pending in snapshot.interrupts:
            return pending.value if isinstance(pending.value, dict) else {}
        return None

    async def resume(self, user: User, thread_id: str, approved: bool) -> AsyncIterator[Event]:
        """Continue an interrupted thread with the admin's decision (BE-19)."""
        log.info("chat_resume", thread_id=thread_id, approved=approved)
        if (refused := await self._refuse_other_users(user, thread_id)) is not None:
            yield refused
            return
        async for event in self._run(Command(resume={"approved": approved}), user, thread_id):
            yield event

    async def _run(self, graph_input: Any, user: User, thread_id: str) -> AsyncIterator[Event]:
        run_id = str(uuid.uuid4())
        config = self.config(user, thread_id, run_id)
        log.info("chat_run_started", run_id=run_id, thread_id=thread_id)
        interrupted = False
        try:
            async for mode, chunk in self.graph.astream(
                graph_input, config, context=self.context, stream_mode=STREAM_MODES
            ):
                for event in to_events(mode, chunk, thread_id):
                    interrupted = interrupted or isinstance(event, InterruptEvent)
                    yield event
            if interrupted:
                return
            snapshot = await self.graph.aget_state(config)
            yield final_event(snapshot.values, run_id)
            log.info("chat_run_finished", run_id=run_id)
        except AssistantError as exc:
            log.warning("chat_run_refused", run_id=run_id, code=exc.code)
            yield ErrorEvent(code=exc.code, message=exc.message)
        except Exception as exc:
            log.exception("chat_run_failed", run_id=run_id, error=type(exc).__name__)
            yield ErrorEvent(code="internal_error", message=UNEXPECTED)

    async def history(self, user: User, thread_id: str) -> dict[str, Any]:
        """The checkpointed state of one of the user's threads ({} if there is none).

        Raises `ForbiddenError` if the thread is someone else's.
        """
        await self.check_owner(user, thread_id)
        return await self._values(thread_id)
