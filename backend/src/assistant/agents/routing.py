"""Where the graph goes after each branching node (spec §5)."""

from assistant.agents.state import AgentState

MAX_RETRIES = 2

INTENT_ROUTES = {
    "simple_qa": "retrieval_agent",
    "deep_research": "research_agent",
    "tool_task": "tool_agent",
    "blocked": "response_agent",
}


def after_guard(state: AgentState) -> str:
    guard = state.get("guard") or {}
    return "response_agent" if guard.get("verdict") == "blocked" else "supervisor"


def after_supervisor(state: AgentState) -> str:
    """The agent for the intent; an unknown or missing intent gets simple retrieval."""
    return INTENT_ROUTES.get(state.get("intent") or "", "retrieval_agent")


def after_tool(state: AgentState) -> str:
    """An admin tool waiting for approval goes to `hitl`; anything else gets answered."""
    pending = state.get("pending_action") or {}
    return "hitl" if pending.get("status") == "awaiting" else "response_agent"


def after_validator(state: AgentState) -> str:
    """The validator decides: `retry` sends the answer back, and it never asks for
    more than MAX_RETRIES retries."""
    validation = state.get("validation") or {}
    return "response_agent" if validation.get("retry") else "finish"
