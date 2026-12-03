"""What every tool is: a name, Pydantic arguments, and an async `run`.

A tool's output is JSON-friendly: a one-line `summary` for the activity row,
`data` for the response agent's prompt and for `python_analysis`, and, for
`knowledge_search`, the evidence chunks the answer may cite. A tool that failed
in a way the agent should carry on from (the MCP server is down) returns an
output with `error` set instead of raising.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from assistant.config import Settings
from assistant.retrieval.search import VectorStore
from assistant.security.audit import AuditLog
from assistant.security.auth import User

MAX_DATA_ROWS = 50  # rows of a tool's data kept in state and shown to the model


@dataclass
class ToolContext:
    """What a tool may use on one call. Built from the verified user, never from the LLM."""

    user: User
    store: VectorStore | None = None
    settings: Settings | None = None
    audit: AuditLog | None = None
    # Earlier tool results in this turn, by tool name: what python_analysis reads.
    datasets: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolOutput:
    summary: str
    data: Any = None
    evidence: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


Run = Callable[[ToolContext, Any], Awaitable[ToolOutput]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[BaseModel]
    run: Run
    needs_approval: bool = False  # admin tools pause for HITL (BE-19)
    input_schema: dict[str, Any] | None = None  # a remote tool's own schema (MCP)

    def schema(self) -> dict[str, Any]:
        """The tool in Anthropic's format, for `bind_tools`."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema or self.args.model_json_schema(),
        }
