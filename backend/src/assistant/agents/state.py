"""`AgentState`: what the graph keeps per thread (spec §5).

Everything in the state is plain JSON-friendly data (dicts, lists, strings), so
the checkpointer can store and reload it without custom serializers.

Some fields describe the whole conversation (`messages`, `summary`); the rest
describe the current turn and are reset by `turn_input()` at the start of each
request. `errors` and `findings` gather entries from many nodes through
reducers; passing `None` clears them.
"""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from assistant.security.auth import User

Intent = Literal["simple_qa", "deep_research", "tool_task", "blocked"]


def gather(current: list[Any] | None, new: list[Any] | None) -> list[Any]:
    """Append `new` to `current`; `None` resets the list (used at the start of a turn)."""
    if new is None:
        return []
    return [*(current or []), *new]


class AgentState(TypedDict, total=False):
    # The conversation, kept across turns by the checkpointer.
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str | None  # older turns, folded in by the memory node (BE-20)
    # {role, department, topics, turns}: who is asking and what they asked before (BE-20).
    user_context: dict[str, Any] | None

    # Who is asking: {"username", "role"}, always from the verified JWT.
    user: dict[str, str]

    # This turn.
    guard: dict[str, Any] | None  # {"verdict": "allowed" | "blocked", "reason", "checked_by"}
    intent: Intent | None
    plan: str | None
    evidence: list[dict[str, Any]]  # retrieved chunks, see `evidence_item()` (BE-13)
    degraded: bool  # retrieval used the fallback, or a model was unavailable
    tool_results: list[dict[str, Any]]
    pending_action: dict[str, Any] | None  # an admin tool waiting for approval (BE-19)
    findings: Annotated[list[dict[str, Any]], gather]  # RLM batch results (BE-16)
    research: dict[str, Any] | None  # the RLM's plan, tasks and themes (BE-16)
    notes: list[str]  # disclosures appended to the answer, e.g. a rejected plan
    answer: str
    citations: list[dict[str, Any]]  # in the frontend's citation shape
    validation: dict[str, Any] | None
    retries: int

    # Failures recorded by nodes instead of raising (spec §5 "Failure handling").
    errors: Annotated[list[dict[str, Any]], gather]


def turn_input(user: User, message: str) -> dict[str, Any]:
    """The graph input for a new message: the message plus a reset of the per-turn fields."""
    return {
        "messages": [HumanMessage(content=message)],
        "user": {"username": user.username, "role": user.role},
        "guard": None,
        "intent": None,
        "plan": None,
        "evidence": [],
        "degraded": False,
        "tool_results": [],
        "pending_action": None,
        "findings": None,
        "research": None,
        "notes": [],
        "answer": "",
        "citations": [],
        "validation": None,
        "retries": 0,
        "errors": None,
    }


def user_of(state: AgentState) -> User:
    return User.model_validate(state["user"])


def last_question(state: AgentState) -> str:
    """The text of the latest user message."""
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message.text
    return ""
