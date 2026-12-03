"""The tool registry: which tools a role gets, and the one way to run a tool.

Enforcement has two layers (spec §4). `bind_tools` gives the model only the
tools the user's role allows, and `run_tool` checks `rbac.authorize()` again on
every call, so a tool name the model invents, or one injected into its output,
still can't run. Every call is bounded by `TOOL_TIMEOUT_SECONDS`.
"""

import asyncio
from collections.abc import Mapping
from typing import Any

import structlog
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from assistant.errors import ToolTimeout
from assistant.security.auth import User
from assistant.security.rbac import authorize, tools_for
from assistant.tools import admin_tools, knowledge_search, python_analysis
from assistant.tools.base import ToolContext, ToolOutput, ToolSpec

log = structlog.get_logger(__name__)

REGISTRY: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        knowledge_search.SPEC,
        python_analysis.SPEC,
        admin_tools.REINDEX,
        admin_tools.AUDIT_LOG,
    )
}


class ToolUnavailable(LookupError):
    """The role may use the tool, but it isn't registered (its server isn't configured)."""


def available_tools(user: User, registry: Mapping[str, ToolSpec] | None = None) -> list[ToolSpec]:
    """The registered tools the user's role allows, in a stable order."""
    registry = REGISTRY if registry is None else registry
    allowed = tools_for(user)
    return [registry[name] for name in sorted(registry) if name in allowed]


def bind_tools(
    model: BaseChatModel, user: User, registry: Mapping[str, ToolSpec] | None = None
) -> Runnable[Any, Any]:
    """The model with only the user's tools bound."""
    return model.bind_tools([spec.schema() for spec in available_tools(user, registry)])


def check_call(
    name: str,
    args: dict[str, Any],
    user: User,
    registry: Mapping[str, ToolSpec] | None = None,
) -> tuple[ToolSpec, BaseModel]:
    """Authorize and validate a call without running it (for one that needs approval)."""
    authorize(user, name)
    registry = REGISTRY if registry is None else registry
    spec = registry.get(name)
    if spec is None:
        raise ToolUnavailable(f"{name} isn't available right now")
    return spec, spec.args.model_validate(args)


async def run_tool(
    name: str,
    args: dict[str, Any],
    context: ToolContext,
    timeout: float,
    registry: Mapping[str, ToolSpec] | None = None,
) -> ToolOutput:
    """Authorize, validate and run one tool call.

    Raises `ForbiddenError` (role), `pydantic.ValidationError` (arguments),
    `ToolUnavailable`, `ToolTimeout`, or whatever the tool raised.
    """
    spec, parsed = check_call(name, args, context.user, registry)
    try:
        return await asyncio.wait_for(spec.run(context, parsed), timeout=timeout)
    except TimeoutError:
        log.warning("tool_timeout", tool=name, timeout=timeout)
        raise ToolTimeout(f"{name} took longer than {timeout:g}s") from None
