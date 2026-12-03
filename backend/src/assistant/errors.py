"""Domain exceptions and how every error becomes a JSON `{code, message}` body.

The codes for 401, 403, 422 and 429 match the frontend's `ApiError` codes
(frontend.md §5). Bodies never include a traceback or exception text from an
unexpected error.
"""

from typing import Any, ClassVar

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

log = structlog.get_logger(__name__)

HTTP_CODES = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    422: "invalid_request",
    429: "rate_limited",
}


class AssistantError(Exception):
    """Base for errors the API turns into a structured response."""

    status_code: ClassVar[int] = 500
    code: ClassVar[str] = "internal_error"
    default_message: ClassVar[str] = "Something went wrong."

    def __init__(self, message: str | None = None) -> None:
        self.message = message or self.default_message
        super().__init__(self.message)

    def extra_body(self) -> dict[str, Any]:
        """Fields added to the `{code, message}` body."""
        return {}

    def headers(self) -> dict[str, str] | None:
        return None


class LLMError(AssistantError):
    status_code = 503
    code = "llm_unavailable"
    default_message = "The language model is unavailable."


class VectorStoreError(AssistantError):
    status_code = 503
    code = "vector_store_unavailable"
    default_message = "The document store is unavailable."


class MCPError(AssistantError):
    status_code = 502
    code = "mcp_error"
    default_message = "An external tool failed."


class ToolTimeout(AssistantError):
    status_code = 504
    code = "tool_timeout"
    default_message = "A tool took too long to respond."


class ValidationError(AssistantError):
    status_code = 422
    code = "invalid_request"
    default_message = "The request is invalid."


class ForbiddenError(AssistantError):
    """The signed-in user's role may not do this."""

    status_code = 403
    code = "forbidden"
    default_message = "You don't have access to this action."


class NothingToResumeError(AssistantError):
    """`POST /chat/resume` on a thread with no action waiting for approval."""

    status_code = 409
    code = "nothing_to_resume"
    default_message = "There's no action waiting for approval in this conversation."


class ThreadNotFoundError(AssistantError):
    status_code = 404
    code = "not_found"
    default_message = "There's no conversation with that ID."


class RateLimitedError(AssistantError):
    """The user's token bucket is empty; `retry_after` is in whole seconds."""

    status_code = 429
    code = "rate_limited"

    def __init__(self, retry_after: int) -> None:
        self.retry_after = retry_after
        super().__init__(f"Too many requests. Please wait {retry_after} seconds.")

    def extra_body(self) -> dict[str, Any]:
        return {"retry_after": self.retry_after}

    def headers(self) -> dict[str, str]:
        return {"Retry-After": str(self.retry_after)}


class NotConfiguredError(AssistantError):
    """A setting the feature needs (usually a secret) is missing."""

    status_code = 503
    code = "not_configured"
    default_message = "The server is missing required configuration."


def error_response(
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    body = {"code": code, "message": message, **(extra or {})}
    return JSONResponse(body, status_code, headers=headers)


def internal_error_response() -> JSONResponse:
    return error_response(500, "internal_error", "Internal server error.")


async def _assistant_error(request: Request, exc: AssistantError) -> JSONResponse:
    log.warning("request_failed", code=exc.code, status=exc.status_code, error=exc.message)
    return error_response(
        exc.status_code, exc.code, exc.message, headers=exc.headers(), extra=exc.extra_body()
    )


async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    code = HTTP_CODES.get(exc.status_code, "http_error")
    return error_response(exc.status_code, code, message, headers=exc.headers)


def _describe(error: dict[str, Any]) -> str:
    # Name the field and the problem, never the submitted value (it may be a password).
    location = ".".join(str(part) for part in error.get("loc", ()))
    return f"{location}: {error.get('msg', 'invalid')}" if location else error.get("msg", "invalid")


async def _request_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    message = "; ".join(_describe(error) for error in exc.errors()) or "The request is invalid."
    return error_response(422, "invalid_request", message)


def register_error_handlers(app: FastAPI) -> None:
    """Map known errors to JSON. Unexpected exceptions are handled by the request middleware."""
    app.add_exception_handler(AssistantError, _assistant_error)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _request_validation_error)
