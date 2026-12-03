"""`POST /chat/stream`: run the agent for a message and stream SSE events (spec §3)."""

from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse

from assistant.agents.events import Event
from assistant.agents.stream import ChatAgent
from assistant.errors import NotConfiguredError
from assistant.security.rate_limit import RateLimitedUser

router = APIRouter(prefix="/chat", tags=["chat"])

# The input guard applies the real length limit and explains it (BE-12); this
# only stops absurd bodies before they reach the graph.
MAX_BODY_MESSAGE = 20_000

THREAD_ID_PATTERN = r"^[A-Za-z0-9._-]{1,128}$"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_BODY_MESSAGE)
    thread_id: str = Field(pattern=THREAD_ID_PATTERN)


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
    """Auth and the rate limit run first, so 401 and 429 are plain JSON responses."""
    return EventSourceResponse(sse(agent.stream(user, body.message, body.thread_id)))
