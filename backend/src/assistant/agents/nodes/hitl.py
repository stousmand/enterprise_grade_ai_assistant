"""`hitl`: pause before an admin tool runs, until the admin approves or rejects it.

`interrupt()` saves the thread and ends the stream with an `interrupt` event
`{action, args, thread_id}`. `POST /chat/resume` continues the same thread with
`Command(resume={"approved": bool})`: LangGraph runs this node again from the
top, `interrupt()` returns the decision, and the tool agent acts on it.
"""

from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from assistant.agents.context import AgentContext
from assistant.agents.events import activity
from assistant.agents.nodes.base import agent_node
from assistant.agents.state import AgentState, user_of


def _reject(state: AgentState) -> dict[str, Any]:
    """If this node fails, the action is treated as rejected: it never runs unapproved."""
    pending = state.get("pending_action") or {}
    return {"pending_action": {**pending, "status": "rejected"}} if pending else {}


def approved(decision: Any) -> bool:
    """Only an explicit `{"approved": true}` (or `True`) approves."""
    if isinstance(decision, dict):
        return decision.get("approved") is True
    return decision is True


@agent_node("hitl", fallback=_reject)
async def hitl(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    pending = state.get("pending_action") or {}
    if pending.get("status") != "awaiting":
        return {}
    action = pending["tool"]
    activity("hitl", "running", action=action)
    decision = interrupt({"action": action, "args": pending["args"]})
    status = "approved" if approved(decision) else "rejected"
    runtime.context.audit.record(f"action_{status}", user_of(state), tool=action)
    activity("hitl", "done", action=action, decision=status)
    return {"pending_action": {**pending, "status": status}}
