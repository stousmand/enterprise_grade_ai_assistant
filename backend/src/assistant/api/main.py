"""The FastAPI app factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from assistant.agents.factory import build_chat_agent
from assistant.agents.stream import ChatAgent
from assistant.api.middleware import RequestContextMiddleware
from assistant.api.routes import auth, chat, health, threads
from assistant.config import Settings, get_settings
from assistant.errors import register_error_handlers
from assistant.resilience import Health
from assistant.security.rate_limit import RateLimiter
from assistant.tools.mcp_client import MCPClient


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open the checkpointer and the MCP session and build the agent, unless a test passed one."""
    if app.state.agent is not None:
        yield
        return
    settings: Settings = app.state.settings
    health: Health = app.state.health
    mcp = MCPClient.from_settings(settings, health) if settings.mcp_enabled else None
    mcp_tools = await mcp.tools() if mcp else []
    try:
        async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db) as checkpointer:
            app.state.agent = build_chat_agent(settings, checkpointer, mcp_tools, health)
            try:
                yield
            finally:
                app.state.agent = None
    finally:
        if mcp:
            await mcp.close()


def create_app(settings: Settings | None = None, agent: ChatAgent | None = None) -> FastAPI:
    """Build the app. Tests pass their own `settings` and, for chat, their own `agent`."""
    app = FastAPI(title="Enterprise AI Assistant API", lifespan=lifespan)
    app.state.settings = settings or get_settings()
    app.state.rate_limiter = RateLimiter(app.state.settings)
    app.state.agent = agent
    app.state.health = Health.from_settings(app.state.settings)

    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(chat.router)
    app.include_router(threads.router)
    return app
