"""The MCP client: the directory server's tools as registry tools (spec §8).

The issue named `langchain-mcp-adapters`, but its latest release (0.3.1) fails
to import with `mcp` 2.x (`RequestContext` moved), so this uses `fastmcp.Client`,
which `fastmcp` already ships. The client lists the server's tools at startup
and turns each into a `ToolSpec` with the server's own JSON schema; the server
validates the arguments.

One stdio session is kept open for the app's lifetime. A failed call closes it
and is retried once on a fresh session (BE-21). Any MCP failure that remains
(the server down, a crash, a tool error, `FAULT_MCP`) comes back as a
`ToolOutput` with `error` set, so the tool agent reports it and carries on.
"""

import asyncio
import shlex
import sys
from collections.abc import Callable
from typing import Any

import structlog
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from pydantic import BaseModel, ConfigDict

from assistant.config import Settings
from assistant.resilience import Health, InjectedFault, retrying
from assistant.tools.base import ToolContext, ToolOutput, ToolSpec

log = structlog.get_logger(__name__)

BUILT_IN_SERVER = [sys.executable, "-m", "assistant.mcp_server"]
CALL_ATTEMPTS = 2  # the second on a fresh session
START_TIMEOUT_SECONDS = 20.0  # to start the server and list its tools
CLOSE_TIMEOUT_SECONDS = 5.0
# A cancelled session still stops its server: the stdio transport closes stdin,
# waits about 2 s, then terminates the process. Leaving earlier orphans that task.
CANCEL_GRACE_SECONDS = 10.0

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

    def __init__(
        self, connect: Callable[[], Client], fault: bool = False, health: Health | None = None
    ) -> None:
        self._connect = connect
        self.fault = fault
        self.health = health
        self._task: asyncio.Task[None] | None = None
        self._stop: asyncio.Event | None = None
        self._client: Client | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_settings(cls, settings: Settings, health: Health | None = None) -> "MCPClient":
        return cls(
            lambda: Client(stdio_transport(settings)), fault=settings.fault_mcp, health=health
        )

    def _report(self, exc: BaseException | None) -> None:
        if self.health is None:
            return
        if exc is None:
            self.health.ok("mcp")
        else:
            self.health.failed("mcp", exc)

    async def _session(self) -> Client:
        async with self._lock:
            if self._client is not None and self._client.is_connected():
                return self._client
            await self._close()
            loop = asyncio.get_running_loop()
            ready: asyncio.Future[Client] = loop.create_future()
            stop = asyncio.Event()
            task = asyncio.create_task(self._own_session(ready, stop), name="mcp-session")
            try:
                async with asyncio.timeout(START_TIMEOUT_SECONDS):
                    client = await asyncio.shield(ready)
            except BaseException:
                await self._end(task, stop, cancel=True)
                raise
            self._task, self._stop, self._client = task, stop, client
            return client

    async def _own_session(self, ready: "asyncio.Future[Client]", stop: asyncio.Event) -> None:
        """The one task that enters and exits the session.

        fastmcp ties a session to the task that entered it, so entering it in one
        request and closing it from another (or from shutdown) could leave its
        task running. Here every other task only uses the client.
        """
        try:
            async with self._connect() as client:
                if not ready.done():
                    ready.set_result(client)
                await stop.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                log.warning("mcp_session_ended", error=type(exc).__name__)

    async def _close(self) -> None:
        task, stop = self._task, self._stop
        self._task, self._stop, self._client = None, None, None
        if task is not None and stop is not None:
            await self._end(task, stop)

    @staticmethod
    async def _end(task: "asyncio.Task[None]", stop: asyncio.Event, cancel: bool = False) -> None:
        """Ask the owner task to exit the session; cancel it if it doesn't in time.

        `cancel` skips the polite step, for a session that never finished starting.
        """
        stop.set()
        if not cancel:
            try:
                async with asyncio.timeout(CLOSE_TIMEOUT_SECONDS):
                    await asyncio.shield(task)
                return
            except TimeoutError:
                log.warning("mcp_close_failed", error="TimeoutError")
            except Exception as exc:  # a dead server can fail its own shutdown
                log.warning("mcp_close_failed", error=type(exc).__name__)
                return
        task.cancel()
        try:
            async with asyncio.timeout(CANCEL_GRACE_SECONDS):
                await task
        except BaseException as exc:  # cancelled, or still stuck: give up on it
            log.warning("mcp_close_cancelled", error=type(exc).__name__)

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
            self._report(exc)
            await self.close()
            return []
        log.info("mcp_tools_loaded", tools=[tool.name for tool in listed])
        self._report(None)
        return [self.spec(tool.name, tool.description or "", tool.input_schema) for tool in listed]

    def spec(self, name: str, description: str, input_schema: dict[str, Any]) -> ToolSpec:
        async def run(context: ToolContext, args: MCPArgs) -> ToolOutput:
            return await self.call(name, args.model_dump())

        return ToolSpec(
            name=name, description=description, args=MCPArgs, run=run, input_schema=input_schema
        )

    async def _call_once(self, name: str, args: dict[str, Any]) -> Any:
        if self.fault:
            raise InjectedFault("FAULT_MCP")
        try:
            session = await self._session()
            return await session.call_tool(name, args, raise_on_error=False)
        except Exception:
            await self.close()  # the next attempt opens a fresh session
            raise

    async def call(self, name: str, args: dict[str, Any]) -> ToolOutput:
        """Call one tool. Never raises for an MCP failure: the output carries the error."""
        try:
            async for attempt in retrying("mcp", CALL_ATTEMPTS, retry_on=lambda exc: True):
                with attempt:
                    result = await self._call_once(name, args)
        except Exception as exc:
            log.warning("mcp_call_failed", tool=name, error=type(exc).__name__)
            self._report(exc)
            return ToolOutput(summary="MCP server unavailable", error="MCP server unavailable")
        self._report(None)
        if result.is_error:
            text = " ".join(getattr(block, "text", "") for block in result.content).strip()
            return ToolOutput(summary="tool error", error=(text or "tool error")[:300])
        data = result.data
        if data is None and result.structured_content:
            data = result.structured_content.get("result", result.structured_content)
        return ToolOutput(summary=summary(name, data), data=data)
