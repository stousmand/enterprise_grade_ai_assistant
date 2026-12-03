"""The MCP client: the directory server's tools as registry tools (spec §8).

The issue named `langchain-mcp-adapters`, but its latest release (0.3.1) fails
to import with `mcp` 2.x (`RequestContext` moved), so this uses `fastmcp.Client`,
which `fastmcp` already ships. The client lists the server's tools at startup
and turns each into a `ToolSpec` with the server's own JSON schema; the server
validates the arguments.

One stdio session is kept open for the app's lifetime and reopened after a
failure. Any MCP failure (the server down, a crash, a tool error) comes back as a
`ToolOutput` with `error` set, so the tool agent reports it and carries on.
"""

import asyncio
import shlex
import sys
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any

import structlog
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from pydantic import BaseModel, ConfigDict

from assistant.config import Settings
from assistant.tools.base import ToolContext, ToolOutput, ToolSpec

log = structlog.get_logger(__name__)

BUILT_IN_SERVER = [sys.executable, "-m", "assistant.mcp_server"]
START_TIMEOUT_SECONDS = 20.0  # to start the server and list its tools
CLOSE_TIMEOUT_SECONDS = 5.0

# What one record is called, for the activity row's summary ("3 employees found").
NOUNS = {
    "employee_directory": "employee",
    "service_catalog": "service",
    "incident_records": "incident",
}


class MCPArgs(BaseModel):
    """Any JSON object: the server validates the arguments against its own schema."""

    model_config = ConfigDict(extra="allow")


def summary(tool: str, data: Any) -> str:
    if not isinstance(data, list):
        return "done"
    noun = NOUNS.get(tool, "record")
    return f"{len(data)} {noun}{'' if len(data) == 1 else 's'} found"


def stdio_transport(settings: Settings) -> StdioTransport:
    """The configured server command, or this package's own server."""
    command = shlex.split(settings.mcp_server_command) or BUILT_IN_SERVER
    return StdioTransport(command=command[0], args=command[1:])


class MCPClient:
    """A long-lived MCP session that turns every failure into an error result."""

    def __init__(self, connect: Callable[[], Client]) -> None:
        self._connect = connect
        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> "MCPClient":
        return cls(lambda: Client(stdio_transport(settings)))

    async def _session(self) -> Client:
        async with self._lock:
            if self._client is not None and self._client.is_connected():
                return self._client
            await self._close()
            stack = AsyncExitStack()
            try:
                async with asyncio.timeout(START_TIMEOUT_SECONDS):
                    client = await stack.enter_async_context(self._connect())
            except BaseException:
                await self._shut(stack)
                raise
            self._stack, self._client = stack, client
            return client

    async def _close(self) -> None:
        stack, self._stack, self._client = self._stack, None, None
        if stack is not None:
            await self._shut(stack)

    @staticmethod
    async def _shut(stack: AsyncExitStack) -> None:
        try:
            async with asyncio.timeout(CLOSE_TIMEOUT_SECONDS):
                await stack.aclose()
        except Exception as exc:  # a dead or stuck server can fail its own shutdown
            log.warning("mcp_close_failed", error=type(exc).__name__)

    async def close(self) -> None:
        async with self._lock:
            await self._close()

    async def tools(self) -> list[ToolSpec]:
        """The server's tools as `ToolSpec`s; empty (and logged) if it can't be reached."""
        try:
            session = await self._session()
            listed = await asyncio.wait_for(session.list_tools(), START_TIMEOUT_SECONDS)
        except Exception as exc:
            log.warning("mcp_unavailable", error=type(exc).__name__, detail=str(exc)[:200])
            await self.close()
            return []
        log.info("mcp_tools_loaded", tools=[tool.name for tool in listed])
        return [self.spec(tool.name, tool.description or "", tool.input_schema) for tool in listed]

    def spec(self, name: str, description: str, input_schema: dict[str, Any]) -> ToolSpec:
        async def run(context: ToolContext, args: MCPArgs) -> ToolOutput:
            return await self.call(name, args.model_dump())

        return ToolSpec(
            name=name, description=description, args=MCPArgs, run=run, input_schema=input_schema
        )

    async def call(self, name: str, args: dict[str, Any]) -> ToolOutput:
        """Call one tool. Never raises for an MCP failure: the output carries the error."""
        try:
            session = await self._session()
            result = await session.call_tool(name, args, raise_on_error=False)
        except Exception as exc:
            log.warning("mcp_call_failed", tool=name, error=type(exc).__name__)
            await self.close()
            return ToolOutput(summary="MCP server unavailable", error="MCP server unavailable")
        if result.is_error:
            text = " ".join(getattr(block, "text", "") for block in result.content).strip()
            return ToolOutput(summary="tool error", error=(text or "tool error")[:300])
        data = result.data
        if data is None and result.structured_content:
            data = result.structured_content.get("result", result.structured_content)
        return ToolOutput(summary=summary(name, data), data=data)
