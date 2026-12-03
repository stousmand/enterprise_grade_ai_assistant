"""`POST /chat/stream` and `POST /chat/resume`: run the agent and stream SSE events (spec §3)."""

from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, StrictBool
from sse_starlette import EventSourceResponse

from assistant.agents.events import Event
from assistant.agents.stream import ChatAgent
from assistant.errors import NotConfiguredError, NothingToResumeError
from assistant.security.rate_limit import RateLimitedUser

router = APIRouter(prefix="/chat", tags=["chat"])

# The input guard applies the real length limit and explains it (BE-12); this
# only stops absurd bodies before they reach the graph.
MAX_BODY_MESSAGE = 20_000

THREAD_ID_PATTERN = r"^[A-Za-z0-9._-]{1,128}$"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_BODY_MESSAGE)
    thread_id: str = Field(pattern=THREAD_ID_PATTERN)


class ResumeRequest(BaseModel):
    thread_id: str = Field(pattern=THREAD_ID_PATTERN)
    approved: StrictBool


def chat_agent(request: Request) -> ChatAgent:
    """The agent the app's lifespan built (or a test passed to `create_app`)."""
    agent = getattr(request.app.state, "agent", None)
    if agent is None:
        raise NotConfiguredError("The assistant isn't ready yet.")
    return agent


Agent = Annotated[ChatAgent, Depends(chat_agent)]


async def sse(events: AsyncIterator[Event]) -> AsyncIterator[dict[str, Any]]:
    async for event in events:
        yield {"event": event.name, "data": event.model_dump_json()}


@router.post("/stream")
async def stream(body: ChatRequest, user: RateLimitedUser, agent: Agent) -> EventSourceResponse:
    """Auth, the rate limit and the thread's owner are checked first, so 401, 429 and 403
    are plain JSON responses."""
    await agent.check_owner(user, body.thread_id)
    return EventSourceResponse(sse(agent.stream(user, body.message, body.thread_id)))


@router.post("/resume")
async def resume(body: ResumeRequest, user: RateLimitedUser, agent: Agent) -> EventSourceResponse:
    """Approve or reject the admin action the thread is waiting on, and stream the rest.

    A thread with nothing waiting gets a plain `409 nothing_to_resume`, before any stream.
    """
    if await agent.pending_action(user, body.thread_id) is None:
        raise NothingToResumeError()
    return EventSourceResponse(sse(agent.resume(user, body.thread_id, body.approved)))
