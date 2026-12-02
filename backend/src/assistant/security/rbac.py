"""Which tools and document namespaces each role may use (spec §4).

Both checks read only the `User` built from the verified JWT. Nothing in a chat
message or from the LLM reaches them, so a prompt can't raise a user's role.
"""

from typing import Literal, get_args

import structlog

from assistant.errors import ForbiddenError
from assistant.security.auth import Role, User

Namespace = Literal["public", "internal", "confidential", "restricted"]
NAMESPACES: tuple[Namespace, ...] = get_args(Namespace)

_VIEWER_TOOLS = frozenset({"knowledge_search"})
_ANALYST_TOOLS = _VIEWER_TOOLS | {
    "python_analysis",
    "employee_directory",
    "service_catalog",
    "incident_records",
}
# The admin tools also need HITL approval; that's the graph's job, not this module's.
_ADMIN_TOOLS = _ANALYST_TOOLS | {"reindex_documents", "view_audit_log"}

ROLE_TOOLS: dict[Role, frozenset[str]] = {
    "viewer": _VIEWER_TOOLS,
    "analyst": _ANALYST_TOOLS,
    "admin": _ADMIN_TOOLS,
}

ROLE_NAMESPACES: dict[Role, tuple[Namespace, ...]] = {
    "viewer": ("public", "internal"),
    "analyst": ("public", "internal", "confidential"),
    "admin": ("public", "internal", "confidential", "restricted"),
}

TOOLS: frozenset[str] = _ADMIN_TOOLS

log = structlog.get_logger(__name__)


def is_allowed(user: User, tool: str) -> bool:
    return tool in ROLE_TOOLS[user.role]


def authorize(user: User, tool: str) -> None:
    """Raise `ForbiddenError` unless the user's role may run the tool. Unknown tools are refused."""
    if not is_allowed(user, tool):
        log.warning("tool_forbidden", tool=tool, user=user.username, role=user.role)
        raise ForbiddenError()


def tools_for(user: User) -> frozenset[str]:
    """The tools the registry may bind to the LLM for this user."""
    return ROLE_TOOLS[user.role]


def namespaces_for(user: User) -> tuple[Namespace, ...]:
    """The Pinecone namespaces this user may query."""
    return ROLE_NAMESPACES[user.role]
