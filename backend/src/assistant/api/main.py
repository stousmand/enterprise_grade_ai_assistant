"""The FastAPI app factory."""

from fastapi import FastAPI

from assistant.api.middleware import RequestContextMiddleware
from assistant.api.routes import auth, health
from assistant.config import Settings, get_settings
from assistant.errors import register_error_handlers
from assistant.security.rate_limit import RateLimiter


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Tests pass their own `settings`; the server uses `get_settings()`."""
    app = FastAPI(title="Enterprise AI Assistant API")
    app.state.settings = settings or get_settings()
    app.state.rate_limiter = RateLimiter(app.state.settings)

    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)

    app.include_router(health.router)
    app.include_router(auth.router)
    return app
