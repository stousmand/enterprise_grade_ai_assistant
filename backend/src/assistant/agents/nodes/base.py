"""The wrapper every node runs in: a failing node records an error, never raises.

Spec §5: "nodes record errors in state instead of raising". The wrapper
catches the exception, publishes a `failed` activity row, adds an entry to
`errors`, and returns the node's fallback update so routing can carry on.
"""

import functools
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime

from assistant.agents.context import AgentContext
from assistant.agents.events import activity
from assistant.agents.state import AgentState
from assistant.errors import ForbiddenError

Update = dict[str, Any]
NodeFn = Callable[[AgentState, Runtime[AgentContext]], Awaitable[Update | Any]]
Fallback = Callable[[AgentState], Update]

log = structlog.get_logger(__name__)


def error_entry(node: str, exc: BaseException) -> dict[str, str]:
    """What goes in `errors`: the node and the exception type, never a traceback."""
    return {"node": node, "error": type(exc).__name__, "message": str(exc)[:200]}


def agent_node(name: str, fallback: Fallback | None = None) -> Callable[[NodeFn], NodeFn]:
    """Wrap a node so an exception becomes a `failed` row and an `errors` entry."""

    def decorate(fn: NodeFn) -> NodeFn:
        @functools.wraps(fn)
        async def run(state: AgentState, runtime: Runtime[AgentContext]) -> Any:
            try:
                return await fn(state, runtime)
            except GraphBubbleUp:  # interrupt() and other control flow must pass through
                raise
            except ForbiddenError:  # a refused action ends the turn with a `forbidden` error
                raise
            except Exception as exc:
                log.exception("node_failed", node=name, error=type(exc).__name__)
                activity(name, "failed", error=type(exc).__name__)
                update = fallback(state) if fallback else {}
                return {**update, "errors": [error_entry(name, exc)]}

        return run

    return decorate
